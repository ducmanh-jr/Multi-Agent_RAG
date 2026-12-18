"""Bounded, inspectable task planning. This is a code policy, not an LLM planner."""
from __future__ import annotations

import re
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal


class ResearchTask(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    question: str = Field(min_length=1, max_length=4000)
    kind: Literal["research", "synthesis"] = "research"
    depends_on: list[str] = Field(default_factory=list, max_length=6)
    focus_terms: list[str] = Field(default_factory=list, max_length=4)
    completion_criteria: list[str] = Field(default_factory=lambda: [
        "Answer the task question with verbatim source evidence.",
        "Every answer claim passes fact-checking against all observed sources.",
    ], min_length=1, max_length=6)
    status: Literal["pending", "active", "complete", "blocked"] = "pending"
    query: str = Field(default="", max_length=4000)
    missing_questions: list[str] = Field(default_factory=list, max_length=16)
    claim_texts: list[str] = Field(default_factory=list, max_length=24)
    evidence_source_ids: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tasks: list[ResearchTask] = Field(min_length=1, max_length=6)
    revision: int = Field(default=1, ge=1)
    last_observed_step: int = Field(default=0, ge=0)
    policy: Literal["bounded_code_v1", "provided"] = "bounded_code_v1"

    @model_validator(mode="after")
    def validate_dependencies(self):
        previous = set()
        for task in self.tasks:
            if task.task_id in previous or not set(task.depends_on) <= previous:
                raise ValueError("Tasks must have unique IDs and depend only on earlier tasks")
            if task.kind == "synthesis" and not task.depends_on:
                raise ValueError("Synthesis requires evidence tasks")
            previous.add(task.task_id)
        return self


_QUERY_STOP = set("a an the and or of to in on for from with by as is are was were be been "
                  "i am my we our you your using only uploaded paper write concise research report "
                  "covering present explain describe discuss what how why which this that these those "
                  "it its were under into about me please give show reported results writing literature review".split())


def evidence_query(text: str) -> str:
    """Keep technical words and signed settings; omit presentation instructions."""
    reference = r"\b(?:table|figure|bảng)\s+\d+[a-z]?\b"
    references = list(dict.fromkeys(re.findall(reference, text, re.I)))
    tokens = re.findall(r"[+−-]?[\w]+(?:[-–][\w]+)*", re.sub(reference, "", text, flags=re.I), re.UNICODE)
    selected = list(dict.fromkeys(t for t in tokens if t.casefold() not in _QUERY_STOP))
    return " ".join([*references, *selected[:40]]) or text.strip()[:4000]


def _focus_key(text: str) -> str:
    return re.sub(r"([+\-])\s+", r"\1", text.casefold().replace("−", "-").replace("–", "-"))


def create_plan(question: str, provided: dict | None = None) -> dict:
    if provided is not None:
        plan = ResearchPlan.model_validate(provided)
        # Supplied plans are task specifications, never trusted completion assertions.
        for task in plan.tasks:
            task.status, task.claim_texts, task.evidence_source_ids = "pending", [], []
            task.missing_questions = []
        plan.revision, plan.last_observed_step, plan.policy = 1, 0, "provided"
        return plan.model_dump()
    # Explicit numbered requirements take precedence over incidental 'compare' words.
    numbered = list(re.finditer(r"(?m)^\s*\d+[.)]\s+", question))
    if len(numbered) >= 2:
        intro = question[:numbered[0].start()].split("\n\n")[0]
        references = list(dict.fromkeys(re.findall(r"\b(?:table|figure|bảng)\s+\d+[a-z]?\b", question, re.I)))
        shared_reference = references[0] if len(references) == 1 else ""
        tasks = []
        for index, match in enumerate(numbered):
            end = numbered[index + 1].start() if index + 1 < len(numbered) else len(question)
            item = question[match.end():end].split("\n\n")[0].strip()
            # The first sentence specifies the evidence; following sentences format it.
            item = re.split(r"(?<=[.!?])\s+(?=[A-Z])", item, maxsplit=1)[0]
            parts = re.split(r",?\s+and\s+(?=(?:what|how|why|whether)\b)", item, flags=re.I)
            for part in parts:
                context = intro if not tasks or not re.search(r"\btable\s+\d+", part, re.I) else ""
                task = ResearchTask(task_id=f"t{len(tasks)+1}", question=part.strip(),
                                    query=evidence_query(part + " " + context + " " + shared_reference))
                settings = re.search(r"\bunder\s+(.+?)\s+in\s+Table\s+\d+", part, re.I)
                if settings:
                    terms = [t.strip(" ,.") for t in re.split(r",|\band\b", settings[1]) if t.strip(" ,.")]
                    if 1 < len(terms) <= 4:
                        task.focus_terms = terms
                tasks.append(task)
        if len(tasks) <= 6:
            return ResearchPlan(tasks=tasks).model_dump()
        # Keep every requirement when it cannot fit the bounded plan.
        return ResearchPlan(tasks=[ResearchTask(task_id="t1", question=question, query=evidence_query(question))]).model_dump()
    comparison = re.fullmatch(
        r"\s*Khi so sánh với ([^,]+),\s*(.+?)\s+(giảm|tăng)\s+(.+?)\s+và\s+(.+?)\s+"
        r"(bao nhiêu lần),?\s+và\s+(có .+?)\??\s*", question, re.I)
    if comparison:
        baseline, method, verb, first, second, amount, final = comparison.groups()
        questions = [f"{method} {verb} {metric} {amount} khi so sánh với {baseline}?" for metric in (first, second)]
        questions.append(f"{method} {final} khi so sánh với {baseline}?")
        def query(q):
            aliases = {"tham số": "trainable parameters", "bộ nhớ gpu": "GPU memory", "độ trễ suy luận": "inference latency"}
            return evidence_query(q + " " + " ".join(en for vi, en in aliases.items() if vi in q.casefold()))
        return ResearchPlan(tasks=[ResearchTask(task_id=f"t{i}", question=q, query=query(q))
                                   for i, q in enumerate(questions, 1)]).model_dump()
    pair = re.search(r"(?:compare|so sánh)\s+(.+?)\s+(?:and|versus|vs\.?|với|và)\s+(.+?)(?:[?.!]|$)", question, re.I)
    tasks = []
    if pair:
        left, right = [part.strip() for part in pair.groups()]
        # Keep the comparison dimension in the goal, not in the second entity name.
        right = re.split(r"\s+(?:in terms of|with respect to|on|về|theo)\s+", right, maxsplit=1, flags=re.I)[0]
        for index, subject in enumerate((left, right), 1):
            tasks.append(ResearchTask(task_id=f"t{index}", question=f"Evidence about {subject}. Research goal: {question}",
                                      query=subject, focus_terms=[subject]))
        tasks.append(ResearchTask(task_id="synthesis", question=question, kind="synthesis",
                                  depends_on=["t1", "t2"], focus_terms=[left, right],
                                  completion_criteria=["Cover both named methods using verified evidence.",
                                                       "Verify all comparison claims before writing."]))
    else:
        questions = [q.strip() for q in re.findall(r"[^?]+\??", question) if q.strip()]
        if len(questions) > 1 and re.fullmatch(
                r"(?:give|include|provide|report|state) (?:both|all) (?:scores|values|figures|numbers|results)[.!]?",
                questions[-1], re.I):
            questions[-2:] = [" ".join(questions[-2:])]
        questions = questions if 1 < len(questions) <= 4 else [question]
        tasks = [ResearchTask(task_id=f"t{i}", question=q, query=q) for i, q in enumerate(questions, 1)]
    return ResearchPlan(tasks=tasks).model_dump()


def active_task(state: dict) -> dict:
    return next((t for t in state.get("research_plan", {}).get("tasks", [])
                 if t["task_id"] == state.get("active_task_id")), {})


def task_question(state: dict) -> str:
    return active_task(state).get("question", state["question"])


def pdf_recovery_due(state: dict) -> bool:
    policy = state.get("budget", {}).get("policy", {})
    reserve_at = policy.get("pdf_recovery_search_at")
    if reserve_at is None or state.get("pdf_recovery_used") or not state.get("remaining_pages"):
        return False
    status = state["status"]
    if status == "summary_no_new_evidence":
        return True
    if status not in {"summary_unverified", "insufficient_evidence", "no_hits"}:
        return False
    if state["search_count"] >= reserve_at:
        return True
    attempts = sum(h.get("task_id") == state.get("active_task_id") for h in state.get("retrieval_history", []))
    return len(state["research_plan"]["tasks"]) > 1 and attempts >= policy["searches_per_task"]


def answer_coverage_gap(question: str, answer: str) -> str | None:
    """Reject obvious non-answers; passing is not a semantic completeness proof."""
    if not answer.strip():
        return "The answer is empty."
    if re.fullmatch(r"[\d\s.,%+\-]+", answer.strip()):
        return "Restate the answer as a complete factual sentence with its subject and quantity."
    # A location is an answer to a 'where' question, but a bare section pointer
    # cannot answer a request for a value, method or result.
    location_question = re.search(r"\bwhere\b|ở đâu|phần nào|mục nào", question, re.I)
    pointer = re.search(
        r"(?:\b(?:reported|provided|described|found|available)\s+in\s+(?:the\s+)?|\bsee\s+(?:the\s+)?)"
        r"(?:appendix|supplement|table|section)\b", answer, re.I)
    if not location_question and pointer and len(answer.split()) <= 18 and not re.search(r"\d", answer):
        return "The answer only points to another section; the requested fact is still missing."
    return None


def update_plan(state: dict, split_claims) -> dict:
    """Reconcile evidence, revise missing questions, and select a dependency-ready task."""
    if not state.get("research_plan") or state.get("stop_reason"):
        return {}
    plan = ResearchPlan.model_validate(state["research_plan"])
    task = next((t for t in plan.tasks if t.task_id == state.get("active_task_id")), None)
    outcome = state.get("agent_result", {})
    event = "keep"
    reason = "await_agent_result"
    changed = False
    observed = state["steps_used"] > plan.last_observed_step
    status = state["status"]
    update = {}
    if task and observed:
        plan.last_observed_step = state["steps_used"]
        reason = "evidence_not_yet_verified"
        if outcome.get("agent") == "factcheck":
            verified = {c["text"]: c for c in state.get("verified_claims", [])}
            contradicted = {review["claim"] for review in state.get("fact_check_results", [])
                            if review["status"] == "ok" and review["label"] == "contradict"}
            # A new source can invalidate a previously completed task.
            for old in plan.tasks:
                if old.status == "complete" and old.claim_texts and not set(old.claim_texts) <= verified.keys():
                    old.status = "pending"
                    old.missing_questions = [text for text in old.claim_texts if text not in verified]
                    changed, reason = True, "previous_evidence_invalidated"
                    if (contradicted.intersection(old.claim_texts)
                            and re.fullmatch(r"(?:the )?research objective[.?]?", old.question, re.I)):
                        old.status = "blocked"
                        old.missing_questions = ["A newly checked source contradicts the earlier research objective claim."]
            claims = split_claims(state.get("draft_answer", ""))
            coverage = _focus_key(" ".join(claims))
            missing_focus = [term for term in task.focus_terms if _focus_key(term) not in coverage]
            gap = answer_coverage_gap(task.question, state.get("draft_answer", ""))
            if claims and set(claims) <= verified.keys() and not missing_focus and not gap:
                task.status, task.claim_texts, task.missing_questions = "complete", claims, []
                task.evidence_source_ids = sorted({verified[c]["source_id"] for c in claims})
                changed, event, reason = True, "advance", "task_claims_verified"
            elif missing_focus or gap:
                task.missing_questions = ([gap] if gap else []) + [f"Evidence answering the question about {term}" for term in missing_focus]
                task.query = evidence_query(" ".join(missing_focus)) if missing_focus else task.query
                update.update(status="insufficient_evidence", active_query=task.query,
                              agent_result=dict(outcome, suggested_action="search", suggested_query=task.query,
                                                missing_information=task.missing_questions))
                changed, reason = True, "task_coverage_missing"
        if outcome.get("missing_information") and task.status != "complete":
            missing = outcome["missing_information"][:16]
            query = outcome.get("suggested_query") or task.query or task.question
            if task.missing_questions != missing or task.query != query:
                task.missing_questions, task.query = missing, query
                changed, reason = True, "repair_missing_questions"
        if outcome.get("agent") == "write" and outcome.get("suggested_action") == "search":
            task.status = "active"
            task.missing_questions = outcome.get("missing_information", [])[:16]
            task.query = outcome.get("suggested_query") or task.question
            changed, reason = True, "writer_requested_more_evidence"
        attempts = sum(h.get("task_id") == task.task_id for h in state.get("retrieval_history", []))
        per_task = state.get("budget", {}).get("policy", {}).get("searches_per_task")
        if (task.status == "active" and not pdf_recovery_due(state | update) and (status == "summary_no_new_evidence" or
                (len(plan.tasks) > 1 and per_task is not None and attempts >= per_task
                 and status in {"summary_unverified", "insufficient_evidence", "no_hits"}))):
            task.status = "blocked"
            task.missing_questions = task.missing_questions or ["Task search allowance exhausted without sufficient evidence."]
            changed, event, reason = True, "advance", "task_evidence_unresolved"
            if status != "summary_no_new_evidence":
                reason = "task_search_budget_exhausted"
            if status == "summary_no_new_evidence":
                blocked = {t.task_id for t in plan.tasks if t.status == "blocked"}
                for dependent in plan.tasks:
                    if dependent.status == "pending" and blocked.intersection(dependent.depends_on):
                        dependent.status = "blocked"
                        dependent.missing_questions = ["A required evidence task was not verified."]
                        blocked.add(dependent.task_id)
    if task is None or task.status in {"complete", "blocked"}:
        completed = {t.task_id for t in plan.tasks if t.status == "complete"}
        next_task = next((t for t in plan.tasks if t.status not in {"complete", "blocked"} and set(t.depends_on) <= completed), None)
        if next_task is not None:
            next_task.status = "active"
            update.update(active_task_id=next_task.task_id, active_query=next_task.query or next_task.question,
                          agent_result={})
            if task is not None:
                # Reuse collected evidence for synthesis; research tasks get their own search.
                update.update(status="retrieved" if next_task.kind == "synthesis" else "task_ready",
                              draft_answer="", evidence_refs=[], evidence_spans=[], summary_diagnostics={})
            changed, event, reason = True, "advance", "activate_dependency_ready_task"
    if changed:
        plan.revision += 1
        if event == "keep":
            event = "revise"
    history = list(state.get("plan_history", []))
    if observed or changed:
        history.append({"step": state["steps_used"], "revision": plan.revision, "event": event,
                        "reason": reason, "task_id": update.get("active_task_id", state.get("active_task_id"))})
    return update | {"research_plan": plan.model_dump(), "plan_history": history}


def plan_complete(state: dict) -> bool:
    tasks = state.get("research_plan", {}).get("tasks", [])
    return bool(tasks) and all(t["status"] == "complete" for t in tasks)


def plan_finished(state: dict) -> bool:
    tasks = state.get("research_plan", {}).get("tasks", [])
    return bool(tasks) and all(t["status"] in {"complete", "blocked"} for t in tasks)


def report_coverage(state: dict, report: dict) -> dict:
    """Structural coverage only; semantic support remains the verifier/Writer's job."""
    claims = {c["claim_id"]: c["text"] for c in state.get("verified_claims", [])}
    cited = {claims[id_] for s in report.get("sentences", []) for id_ in s["claim_ids"] if id_ in claims}
    tasks = state.get("research_plan", {}).get("tasks", [])
    covered = [t["task_id"] for t in tasks if t["status"] == "complete" and t["claim_texts"]
               and set(t["claim_texts"]) <= cited]
    missing = [{"task_id": t["task_id"], "question": t["question"], "missing_information": t["missing_questions"]}
               for t in tasks if t["task_id"] not in covered]
    return {"complete": bool(tasks) and not missing, "covered_tasks": covered, "missing_tasks": missing}
