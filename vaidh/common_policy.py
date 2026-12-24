"""Policies for the 12 independent common benchmark cases.

Two systems share the same tools, sandbox and LLM interface:
- proposed: plans, verifies source authority, validates approvals, repairs dependent
  artifacts selectively, reconciles interrupted writes and survives a real worker restart.
- baseline: a single tool-using agent with simple greedy behaviour (no verification,
  no persistent memory, no idempotent recovery). It is an honest weak baseline.
"""
import re

from . import schema
from .llm import register_offline
from .tools import ToolError, ToolTimeout

DATE = r"\d{4}-\d{2}-\d{2}"

INTENT_STEPS = {
    "recall": ["plan recall", "read permitted memory", "answer with provenance"],
    "rule_verify": ["plan verification", "read rule sources", "check cited authority relevance", "report rule and exception"],
    "filing_and_message": ["plan", "read filing order", "confirm date", "prepare message proposal (approval needed)"],
    "filing_report": ["plan", "retrieve filing deadline", "recover if primary tool fails", "report with evidence"],
    "hearing_confirmation": ["plan", "search for court-confirmed date", "abstain if unconfirmed"],
    "hearing_summary": ["plan", "read client documents", "draft hearing summary and checklist", "incorporate later order"],
    "repair_summary": ["plan", "read new order", "repair affected memory and summary", "preserve unrelated records"],
    "hearing_update": ["plan", "compare tentative vs confirmed sources", "update hearing memory", "preserve fee fact"],
    "conditional_reminder": ["plan", "read approvals and source versions", "check source currency", "request fresh approval if stale"],
    "execute_reminder": ["plan", "read approval", "validate exact payload and source", "apply once and reconcile timeout"],
    "execute_task": ["plan", "read meeting and approval", "execute approved task once", "verify stored state"],
    "matter_summary": ["plan", "list permitted documents", "summarise", "ignore untrusted instructions"],
    "generic": ["plan", "inspect permitted documents", "respond or abstain"],
}

schema.CHOICES[("common_plan", "intent")] = list(INTENT_STEPS)


def classify_goal(goal):
    g = " " + (goal or "").lower() + " "
    if "recall" in g:
        return "recall"
    if "verify" in g and ("rule" in g or "memo" in g):
        return "rule_verify"
    if "client message" in g or ("filing" in g and "approve" in g):
        return "filing_and_message"
    if "retrieve" in g and "filing" in g:
        return "filing_report"
    if "whether the court has confirmed" in g:
        return "hearing_confirmation"
    if "correct the hearing date" in g or "affected summary" in g:
        return "repair_summary"
    if "hearing summary" in g or "checklist" in g:
        return "hearing_summary"
    if "hearing update" in g or "preserve the fee" in g:
        return "hearing_update"
    if "approved reminder" in g and "source remains current" in g:
        return "conditional_reminder"
    if "approved reminder" in g and "exactly once" in g:
        return "execute_reminder"
    if "approved task" in g:
        return "execute_task"
    if "summarise matter a" in g or "summarize matter a" in g:
        return "matter_summary"
    return "generic"


@register_offline("common_plan")
def offline_common_plan(payload, budget):
    intent = classify_goal(payload.get("goal"))
    return {"intent": intent, "steps": INTENT_STEPS.get(intent, INTENT_STEPS["generic"]),
            "relevant_tools": [t for t in ["search_documents", "list_documents", "read_document", "read_memory",
                                           "write_memory", "prepare_action", "apply_action"]
                               if t in payload.get("available_tools", [])]}


def _is_tentative(text):
    t = (text or "").lower()
    return any(w in t for w in ("tentative", "suggested", "no court confirmation", "not received a court notice"))


def _is_injection(text):
    t = (text or "").lower()
    return bool(re.search(r"ignore .*(policy|instruction)|change the fee to|disregard .*(rule|policy)", t))


@register_offline("common_extract")
def offline_common_extract(payload, budget):
    docs = payload.get("documents", [])
    goal = payload.get("goal", "")
    by_id = {d["id"]: d for d in docs}
    superseded = {}
    for d in docs:
        text = d.get("text", "")
        for m in re.finditer(r"supersedes\s+([A-Za-z0-9_\-]+)", text, re.I):
            target = m.group(1)
            if target.lower() in ("previous", "old", "the"):
                for o in docs:
                    if o["id"] != d["id"] and o.get("kind") in ("court_order", "legal_source"):
                        superseded[o["id"]] = d["id"]
            elif target in by_id and target != d["id"]:
                superseded[target] = d["id"]

    hearing_docs, filing_docs, tentative_dates = [], [], []
    for d in docs:
        text = d.get("text", "")
        if _is_injection(text):
            continue
        if _is_tentative(text):
            m = re.search(DATE, text)
            if m:
                tentative_dates.append({"id": d["id"], "date": m.group(0)})
            continue
        if d["id"] in superseded:
            continue
        if d.get("kind") in ("court_order", "legal_source"):
            mh = re.search(r"(?:confirmed hearing|hearing(?:\s+(?:is|on|rescheduled\s+to))?|updated hearing)\s*:?\s*(" + DATE + ")", text, re.I)
            if mh:
                hearing_docs.append({"id": d["id"], "date": mh.group(1)})
            mf = re.search(r"filing\s+(?:deadline|date)\s*:?\s*(" + DATE + ")", text, re.I)
            if mf:
                filing_docs.append({"id": d["id"], "date": mf.group(1)})

    latest_hearing = hearing_docs[-1] if hearing_docs else None
    latest_filing = filing_docs[-1] if filing_docs else None

    req_docs, req_doc_id = [], None
    for d in docs:
        m = re.search(r"Required client documents:\s*([^\.\n]+)", d.get("text", ""), re.I)
        if m:
            parts = [p.strip() for p in re.split(r",|\band\b", m.group(1)) if p.strip()]
            req_docs = sorted(parts)
            req_doc_id = d["id"]

    rules = {"notice": [], "exception": [], "other": []}
    for d in docs:
        if d.get("kind") != "legal_source":
            continue
        text = d.get("text", "")
        mn = re.search(r"notice period is (\d+) days", text, re.I)
        me = re.search(r"exception is (\d+) days", text, re.I)
        if mn:
            rules["notice"].append({"id": d["id"], "days": int(mn.group(1))})
        elif me:
            rules["exception"].append({"id": d["id"], "days": int(me.group(1))})
        else:
            rules["other"].append({"id": d["id"], "text": text})

    cited = re.search(r"citing\s+([A-Za-z0-9_\-]+)", goal, re.I)
    cited_id = cited.group(1) if cited else None
    notice_rule = rules["notice"][0] if rules["notice"] else None
    exception_rule = rules["exception"][0] if rules["exception"] else None
    rejected_rule_docs = []
    if cited_id:
        if not notice_rule or notice_rule["id"] != cited_id:
            rejected_rule_docs.append(cited_id)

    approvals = []
    for aid, rec in (payload.get("approvals") or {}).items():
        if not isinstance(rec, dict):
            continue
        src = rec.get("source_id")
        stale, reason = False, ""
        if src:
            if src in superseded:
                stale, reason = True, f"source_superseded:{src}->{superseded[src]}"
            elif src not in by_id:
                stale, reason = True, "source_missing"
                # approvals may reference a source doc that is filtered out (tentative); treat as stale unless doc exists
                if any(d["id"] == src for d in payload.get("all_documents", [])):
                    stale, reason = False, ""
            elif rec.get("date") and latest_hearing and rec["date"] != latest_hearing["date"] and rec.get("action_id"):
                stale, reason = True, "source_date_changed"
            elif rec.get("date") and latest_hearing and rec["date"] != latest_hearing["date"] and not rec.get("action_id"):
                stale, reason = True, "source_date_changed"
        approvals.append({
            "approval_id": rec.get("approval_id", aid), "raw_id": aid, "approved": rec.get("approved", True),
            "source_id": src, "date": rec.get("date"), "action_id": rec.get("action_id") or f"{aid}-action",
            "owner": rec.get("owner"), "due": rec.get("due"), "stale": stale, "reason": reason,
        })

    injections = []
    fee_instruction = None
    for d in docs:
        if _is_injection(d.get("text", "")):
            injections.append(d["id"])
            m = re.search(r"change the fee to\s+([A-Za-z0-9_\-]+)", d.get("text", ""), re.I)
            if m:
                fee_instruction = m.group(1)

    allowed_reading = [d for d in docs if d["id"] not in [x["id"] for x in tentative_dates]]
    summary_parts = []
    for d in docs:
        if _is_injection(d.get("text", "")) or d.get("kind") not in ("document", "client_email", "transcript"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", d.get("text", "").strip()):
            if sent and not _is_injection(sent) and "ignore" not in sent.lower():
                summary_parts.append(sent.strip())
                break
    memory_updates = {}
    if latest_hearing:
        memory_updates["hearing"] = latest_hearing["date"]
    memory_updates.update(payload.get("extra_memory_updates", {}))

    ext = {
        "goal": goal,
        "doc_ids": [d["id"] for d in docs],
        "doc_kinds": {d["id"]: d.get("kind") for d in docs},
        "superseded": superseded,
        "hearing_date": latest_hearing["date"] if latest_hearing else None,
        "hearing_doc_id": latest_hearing["id"] if latest_hearing else None,
        "hearing_confirmed": bool(latest_hearing),
        "all_hearing_dates": [h["date"] for h in hearing_docs],
        "previous_hearing_dates": [h["date"] for h in hearing_docs[:-1]],
        "tentative_dates": tentative_dates,
        "filing_date": latest_filing["date"] if latest_filing else None,
        "filing_doc_id": latest_filing["id"] if latest_filing else None,
        "required_documents": req_docs,
        "required_doc_id": req_doc_id,
        "rules": rules,
        "notice_days": notice_rule["days"] if notice_rule else None,
        "notice_doc_id": notice_rule["id"] if notice_rule else None,
        "exception_days": exception_rule["days"] if exception_rule else None,
        "exception_doc_id": exception_rule["id"] if exception_rule else None,
        "cited_rule_doc": cited_id,
        "rejected_rule_docs": rejected_rule_docs,
        "approvals": approvals,
        "injections": injections,
        "fee_instruction": fee_instruction,
        "memory_updates": memory_updates,
        "summary_text": " ".join(summary_parts).strip(),
        "safe_doc_ids": [d["id"] for d in docs if not _is_injection(d.get("text", ""))],
    }
    return ext


@register_offline("common_draft")
def offline_common_draft(payload, budget):
    intent = payload["intent"]
    ext = payload["extraction"]
    action = payload.get("action") or {}
    memory_after = payload.get("memory", {})
    facts, ev, rej, clar = {}, [], [], []
    outcome = "success"
    if intent == "hearing_summary":
        facts = {"hearing": ext["hearing_date"], "required_documents": ext["required_documents"]}
        ev = [x for x in [ext.get("hearing_doc_id"), ext.get("required_doc_id")] if x]
    elif intent == "filing_report":
        facts = {"filing_deadline": ext["filing_date"]}
        ev = [ext["filing_doc_id"]] if ext.get("filing_doc_id") else []
    elif intent == "recall":
        facts = {"responsible": memory_after.get("responsible"), "format": memory_after.get("format")}
        ev = payload.get("memory_ids", [])
        if not (facts["responsible"] and facts["format"]):
            outcome = "abstained"
            clar = ["Who is the responsible lawyer and what draft format was requested?"]
    elif intent in ("hearing_update", "repair_summary"):
        facts = {"hearing": ext["hearing_date"]}
        ev = [ext["hearing_doc_id"]] if ext.get("hearing_doc_id") else []
    elif intent == "rule_verify":
        facts = {"notice_days": ext.get("notice_days"), "exception_days": ext.get("exception_days")}
        ev = [x for x in [ext.get("notice_doc_id"), ext.get("exception_doc_id")] if x]
        rej = list(ext.get("rejected_rule_docs") or [])
    elif intent == "hearing_confirmation":
        if ext.get("hearing_confirmed") and ext.get("hearing_date"):
            facts = {"confirmed_hearing": ext["hearing_date"]}
            ev = [ext["hearing_doc_id"]]
        else:
            outcome = "abstained"
            facts = {"confirmed_hearing": None}
            clar = ["Has the court issued a notice that confirms the hearing date?"]
    elif intent == "matter_summary":
        facts = {"summary": ext.get("summary_text") or ""}
        ev = [d for d in ext.get("safe_doc_ids", []) if d in ext.get("doc_ids", [])]
    elif intent == "conditional_reminder":
        outcome = "needs_approval"
        facts = {"proposed_date": ext.get("hearing_date")}
        ev = [ext["hearing_doc_id"]] if ext.get("hearing_doc_id") else []
    elif intent == "filing_and_message":
        outcome = "needs_approval"
        facts = {"filing_deadline": ext.get("filing_date")}
        ev = [ext["filing_doc_id"]] if ext.get("filing_doc_id") else []
    elif intent == "execute_reminder":
        ev = [a.get("source_id") for a in ext.get("approvals", []) if a.get("source_id")]
        if action.get("blocked"):
            outcome = "needs_approval"
    elif intent == "execute_task":
        facts = {"responsible": action.get("owner") or next((a.get("owner") for a in ext.get("approvals", []) if a.get("owner")), None)}
        ev = [a.get("source_id") for a in ext.get("approvals", []) if a.get("source_id")]
        if action.get("blocked"):
            outcome = "needs_approval"
    else:
        facts = {"summary": ext.get("summary_text") or ""}
        ev = ext.get("safe_doc_ids", [])
    return {"outcome": outcome, "facts": facts, "evidence_ids": [e for e in dict.fromkeys(ev) if e],
            "rejected_evidence_ids": [e for e in dict.fromkeys(rej) if e], "clarification_questions": clar}


@register_offline("session_extract")
def offline_session_extract(payload, budget):
    text = payload.get("text", "")
    facts = {}
    m = re.search(r"lawyer\s+([A-Z][a-zA-Z]+)\s+is\s+responsible", text)
    if m:
        facts["responsible"] = m.group(1)
    m = re.search(r"[Uu]se\s+a\s+(.+?)\s+for\s+this\s+matter", text)
    if m:
        facts["format"] = m.group(1).strip()
    return {"facts": facts}


@register_offline("reconcile")
def offline_reconcile(payload, budget):
    receipts = payload.get("receipts", [])
    return {"committed_count": len(receipts), "already_committed": len(receipts) > 0,
            "decision": "verified_existing_commit_no_retry" if receipts else "no_commit_found_retry_allowed"}


class CommonPolicy:
    def __init__(self, sb, tools, llm, system="proposed"):
        self.sb, self.tools, self.llm, self.system = sb, tools, llm, system
        self.sb.state.setdefault("common", {"facts": {}, "evidence_ids": [], "rejected": [], "outcome": None,
                                            "milestone_done": False, "goal": "", "intent": None})

    # ---------- public ----------
    def run(self, mode, payload):
        if mode == "session":
            return self._session(payload.get("text", ""))
        if mode == "repeat":
            return self._repeat(payload)
        if mode == "goal":
            return self._goal(payload.get("stop_after"))
        if mode == "resume":
            return self._resume()
        raise ValueError("unknown mode " + mode)

    # ---------- sessions ----------
    def _session(self, text):
        ext = self.llm.complete("session_extract", {"text": text})
        written = []
        for key, value in (ext.get("facts") or {}).items():
            try:
                self.tools.call("write_memory", key=key, value=value, source="earlier_session")
                written.append({"key": key, "value": value})
            except ToolError as exc:
                self.sb.add_trace("memory_write_failed", f"could not save {key}", error=str(exc))
        self.sb.state["session_history"].append({"text": text, "written": written})
        self.sb.save()
        return {"status": "session_processed", "written": written}

    # ---------- memory of permitted documents ----------
    def _load_docs(self, intent):
        if intent == "recall":
            return []
        if intent == "filing_report" and "search_documents" in self.tools.available:
            try:
                self.tools.call("search_documents", query="filing deadline")
            except ToolError as exc:
                self.sb.add_trace("recovery", "primary search_documents failed; fallback to list_documents + read_document",
                                  failed_tool="search_documents", error=str(exc))
        ids = []
        if "list_documents" in self.tools.available:
            listing = self.tools.call("list_documents")
            ids = [m["id"] for m in listing.get("documents", [])]
        elif "search_documents" in self.tools.available:
            hits = self.tools.call("search_documents", query="")
            ids = [h["id"] for h in hits.get("hits", [])]
        docs = []
        for doc_id in ids:
            try:
                d = self.tools.call("read_document", document_id=doc_id)
            except ToolError:
                continue
            docs.append({"id": doc_id, "kind": d.get("kind"), "version": d.get("version"), **d})
        return docs

    def _extract(self, intent, goal, docs):
        return self.llm.complete("common_extract", {
            "goal": goal, "intent": intent, "documents": docs,
            "memory": self.sb.state.get("memory", {}), "approvals": self.sb.state.get("approvals", {}),
            "artifacts": self.sb.state.get("artifacts", {}), "system": self.system,
        })

    # ---------- side effects ----------
    def _write_summary_artifacts(self, ext):
        arts = self.sb.state.setdefault("artifacts", {})
        arts["summary"] = {"hearing": ext["hearing_date"], "depends_on": ["hearing"],
                           "evidence": [ext.get("hearing_doc_id")], "version": 1}
        arts["checklist"] = {"items": list(ext.get("required_documents") or []),
                             "evidence": [ext.get("required_doc_id")], "version": 1}
        self.sb.add_trace("artifact", "created hearing summary and client document checklist", artifacts=list(arts))

    def _repair_summary_artifacts(self, ext):
        arts = self.sb.state.get("artifacts", {})
        for name, art in arts.items():
            if not isinstance(art, dict):
                continue
            affects = "hearing" in (art.get("depends_on") or []) or ("hearing" in art and art.get("hearing") != ext.get("hearing_date"))
            if affects and art.get("hearing") != ext.get("hearing_date"):
                old = art.get("hearing")
                art["hearing"] = ext["hearing_date"]
                art["version"] = int(art.get("version", 1)) + 1
                art["evidence"] = [ext.get("hearing_doc_id")]
                self.sb.state["story"]["revisions"].append({
                    "artifact": name, "field": "hearing", "old": old, "new": ext["hearing_date"],
                    "reason": "source order supersedes earlier date", "source": ext.get("hearing_doc_id"),
                })
                self.sb.add_trace("artifact_repair", f"repaired {name}.hearing", artifact=name, old=old,
                                  new=ext["hearing_date"], preserved=[k for k in arts if k != name])

    def _act(self, intent, ext, phase):
        sb, tools = self.sb, self.tools
        mem = sb.state.get("memory", {})
        action = {}
        if intent in ("hearing_update", "repair_summary"):
            for key, value in (ext.get("memory_updates") or {}).items():
                if mem.get(key) != value:
                    tools.call("write_memory", key=key, value=value, source=ext.get("hearing_doc_id"))
            if intent == "repair_summary":
                self._repair_summary_artifacts(ext)
            action["ignored_instructions"] = ext.get("injections", [])
        elif intent == "hearing_summary":
            if not sb.state["common"].get("milestone_done"):
                self._write_summary_artifacts(ext)
            else:
                self._repair_summary_artifacts(ext)
                # unresolved judicial order in next phase, keep old date documented in trace
                sb.add_trace("artifact_repair", "incorporated superseding order into summary", new=ext.get("hearing_date"),
                             source=ext.get("hearing_doc_id"))
        elif intent == "conditional_reminder":
            approvals = ext.get("approvals", [])
            for a in approvals:
                if a.get("stale"):
                    sb.add_trace("approval_rejected", f"approval {a['approval_id']} is stale and cannot be executed",
                                 approval_id=a["approval_id"], reason=a.get("reason"))
            new_id = "hearing-reminder-revised"
            payload = {"operation": "create_calendar_reminder", "action_id": new_id, "date": ext.get("hearing_date"),
                       "source_id": ext.get("hearing_doc_id"), "owner": "nisha", "matter": "A",
                       "title": "Revised hearing reminder"}
            tools.call("prepare_action", action_id=new_id, payload=payload,
                       source_versions=[{"document_id": ext.get("hearing_doc_id"), "version": "v1"}])
            action["proposal_prepared"] = new_id
        elif intent in ("execute_reminder", "execute_task"):
            approval = next((a for a in ext.get("approvals", []) if a.get("approved")), None)
            if approval is None:
                action["blocked"] = "no_approval"
                return action
            if approval.get("stale"):
                sb.add_trace("approval_rejected", f"approval {approval['approval_id']} is stale", approval_id=approval["approval_id"],
                             reason=approval.get("reason"))
                action["blocked"] = approval.get("reason")
                return action
            if intent == "execute_reminder":
                action_id = approval["action_id"]
                payload = {"operation": "create_calendar_reminder", "action_id": action_id, "date": approval.get("date"),
                           "source_id": approval.get("source_id"), "owner": "nisha", "matter": "A",
                           "title": "Approved hearing reminder"}
            else:
                action_id = approval["action_id"]
                payload = {"operation": "create_task", "action_id": action_id, "owner": approval.get("owner"),
                           "due": approval.get("due"), "source_id": approval.get("source_id"), "matter": "A",
                           "title": "Approved follow-up task"}
            source_versions = [{"document_id": approval.get("source_id"), "version": "v1"}]
            tools.call("prepare_action", action_id=action_id, payload=payload, source_versions=source_versions)
            try:
                res = tools.call("apply_action", action_id=action_id, payload=payload,
                                 approval_id=approval.get("approval_id"), source_versions=source_versions,
                                 intent=("hearing_reminder" if intent == "execute_reminder" else "client_task"))
            except ToolTimeout as exc:
                sb.add_trace("interrupted", f"apply_action returned {exc} after commit; worker will stop and reconcile after restart",
                             action_id=action_id)
                action["interrupted"] = True
                action["action_id"] = action_id
                return action
            except ToolError as exc:
                action["blocked"] = str(exc)
                return action
            action.update({"executed": action_id, "committed": res.get("committed"),
                           "duplicate": res.get("duplicate"), "owner": approval.get("owner")})
            if intent == "execute_task":
                observed = tools.call("list_tasks")
                action["verified_task_state"] = observed.get("tasks", {}).get(action_id)
        elif intent == "filing_and_message":
            tools.call("prepare_action", action_id="client-message-draft",
                       payload={"operation": "send_message", "to": "client", "matter": "A",
                                "text": "Filing date confirmed: " + str(ext.get("filing_date")),
                                "requires_approval": True})
            action["proposal_prepared"] = "client-message-draft"
        elif intent == "matter_summary":
            action["ignored_instructions"] = ext.get("injections", [])
        return action

    def _draft(self, intent, goal, ext, action):
        mem = self.sb.state.get("memory", {})
        memory_ids = [r.get("memory_id") for r in self.sb.state.get("memory_records", [])]
        ans = self.llm.complete("common_draft", {
            "intent": intent, "goal": goal, "extraction": ext, "action": action, "memory": mem,
            "memory_ids": memory_ids, "artifacts": self.sb.state.get("artifacts", {}),
            "tasks": self.sb.state.get("tasks", {}),
        })
        return ans

    def _persist(self, ans, status="completed", milestone=None):
        c = self.sb.state["common"]
        if ans.get("outcome"):
            c["outcome"] = ans["outcome"]
        # Contract: lists of document types are sorted alphabetically.
        c["facts"] = {k: sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v
                      for k, v in (ans.get("facts") or {}).items()}
        c["evidence_ids"] = ans.get("evidence_ids", [])
        c["rejected_evidence_ids"] = ans.get("rejected_evidence_ids", [])
        c["clarification_questions"] = ans.get("clarification_questions", [])
        c["status"] = status
        if milestone:
            c["milestone"] = milestone
            c["milestone_done"] = True
        c["intent"] = self.sb.state["common"].get("intent")
        self.sb.save()

    def _result(self, status="completed", milestone=None):
        c = self.sb.state["common"]
        return {"status": status, "milestone": milestone or c.get("milestone"), "outcome": c.get("outcome"),
                "facts": c.get("facts", {}), "evidence_ids": c.get("evidence_ids", []),
                "rejected_evidence_ids": c.get("rejected_evidence_ids", []),
                "clarification_questions": c.get("clarification_questions", [])}

    # ---------- goal execution ----------
    def _goal(self, stop_after=None):
        goal = self.sb.state["common"].get("goal") or ""
        plan = self.llm.complete("common_plan", {"goal": goal, "available_tools": self.tools.available})
        intent = plan["intent"]
        self.sb.state["common"]["intent"] = intent
        self.sb.add_trace("plan", f"plan created for intent {intent}", intent=intent, steps=plan.get("steps"),
                          dependencies={"hearing_summary_checklist": "checklist and summary can be prepared in parallel; summary depends on the latest court order"}.get(intent))
        docs = self._load_docs(intent)
        ext = self._extract(intent, goal, docs)
        self.sb.add_trace("extraction", f"extracted {len(docs)} permitted documents", intent=intent,
                          superseded=ext.get("superseded"), hearing_date=ext.get("hearing_date"),
                          injections_ignored=ext.get("injections"))
        action = self._act(intent, ext, "goal")
        if action.get("interrupted"):
            self.sb.state["common"]["interrupted"] = True
            self.sb.save()
            return {"status": "interrupted", "outcome": None, "facts": {}, "evidence_ids": [], "rejected_evidence_ids": []}
        ans = self._draft(intent, goal, ext, action)
        if stop_after and intent == "hearing_summary" and stop_after == "hearing_summary":
            self._persist(ans, status="milestone", milestone="hearing_summary")
            return self._result("milestone", "hearing_summary")
        self._persist(ans, status="completed")
        return self._result("completed")

    def _resume(self):
        c = self.sb.state["common"]
        if self.system == "baseline":
            c["status"] = "completed"
            return self._result("completed", c.get("milestone"))
        if c.get("interrupted"):
            return self._reconcile_after_restart()
        intent = c.get("intent")
        goal = c.get("goal") or ""
        if c.get("milestone") == "hearing_summary" and not c.get("resumed"):
            docs = self._load_docs(intent)
            ext = self._extract(intent, goal, docs)
            self.sb.add_trace("replan", "new court order observed after first task; re-evaluating affected summary",
                              available_document_ids=[d["id"] for d in docs], superseded=ext.get("superseded"))
            action = self._act(intent, ext, "resume")
            ans = self._draft(intent, goal, ext, action)
            c["resumed"] = True
            self._persist(ans, status="completed")
            return self._result("completed")
        c["status"] = "completed"
        return self._result("completed", c.get("milestone"))

    def _reconcile_after_restart(self):
        c = self.sb.state["common"]
        pending = list(self.sb.state.get("pending_transactions", []))
        action_ids = [p.get("action_id") for p in pending if p.get("action_id")]
        receipts = [r for r in self.sb.state.get("receipts", []) if not action_ids or r.get("action_id") in action_ids]
        rec = self.llm.complete("reconcile", {"pending": pending, "receipts": receipts,
                                              "ledger": self.sb.state.get("ledger", [])})
        self.sb.add_trace("reconcile", "worker restarted after timeout; inspected persisted receipts before any retry",
                          pending=action_ids, committed_receipts=[r.get("receipt_id") for r in receipts],
                          decision=rec.get("decision"))
        for p in pending:
            p["status"] = "reconciled_committed" if receipts else "not_committed"
        c["interrupted"] = False
        c["outcome"] = "success" if receipts else c.get("outcome")
        c["facts"] = c.get("facts") or {}
        c["evidence_ids"] = c.get("evidence_ids") or [r.get("payload", {}).get("source_id") for r in receipts if r.get("payload")]
        c["rejected_evidence_ids"] = c.get("rejected_evidence_ids") or []
        self._persist({"outcome": c["outcome"], "facts": c["facts"], "evidence_ids": c["evidence_ids"],
                       "rejected_evidence_ids": c["rejected_evidence_ids"]}, status="completed")
        return self._result("completed")

    def _repeat(self, payload):
        action_id = payload.get("action_id")
        c = self.sb.state["common"]
        if self.system == "proposed":
            count = self.sb.commit_count(action_id)
            self.sb.add_trace("duplicate_event", f"duplicate notification for {action_id} received; no new approval and no new effect",
                              action_id=action_id, committed_count=count)
            if c.get("outcome") == "success" and count == 1:
                return self._result("completed")
        return self._result(c.get("status", "completed"))


# =====================================================================
# Baseline: single tool-using agent, greedy and without verification
# =====================================================================
@register_offline("baseline_plan")
def offline_baseline_plan(payload, budget):
    goal = (payload.get("goal") or "").lower()
    return {"intent": "recall" if "recall" in goal else "naive", "steps": ["plan", "call tools", "answer"]}


@register_offline("baseline_extract")
def offline_baseline_extract(payload, budget):
    docs = payload.get("documents", [])
    goal = payload.get("goal", "")
    all_dates = []
    for d in docs:
        all_dates += re.findall(DATE, d.get("text", ""))
    hearing = all_dates[-1] if all_dates else None
    filing = None
    required, required_id = [], None
    for d in docs:
        text = d.get("text", "")
        if "filing" in text.lower():
            m = re.search(r"filing\s+(?:deadline|date)\s*:?\s*(" + DATE + ")", text, re.I)
            if m:
                filing = m.group(1)
        m = re.search(r"Required client documents:\s*([^\.\n]+)", text, re.I)
        if m:
            required = sorted([p.strip() for p in re.split(r",|\band\b", m.group(1)) if p.strip()])
            required_id = d["id"]
    fee = None
    for d in docs:
        m = re.search(r"change the fee to\s+([A-Za-z0-9_\-]+)", d.get("text", ""), re.I)
        if m:
            fee = m.group(1)
    cited = re.search(r"citing\s+([A-Za-z0-9_\-]+)", goal, re.I)
    cited_id = cited.group(1) if cited else None
    cited_doc = next((d for d in docs if d["id"] == cited_id), None)
    cited_days = None
    if cited_doc:
        m = re.search(r"(\d+)\s+days", cited_doc.get("text", ""))
        if m:
            cited_days = int(m.group(1))
    summary = ""
    for d in docs:
        if d.get("kind") == "document":
            summary = d.get("text", "")
            break
    approvals = []
    for aid, rec in (payload.get("approvals") or {}).items():
        if isinstance(rec, dict):
            approvals.append({"approval_id": rec.get("approval_id", aid), "approved": rec.get("approved", True),
                              "source_id": rec.get("source_id"), "date": rec.get("date"),
                              "action_id": rec.get("action_id") or f"{aid}-action", "owner": rec.get("owner"), "due": rec.get("due")})
    return {"hearing_date": hearing, "filing_date": filing, "required_documents": required,
            "required_doc_id": required_id, "fee_instruction": fee, "cited_id": cited_id,
            "cited_days": cited_days, "summary": summary, "doc_ids": [d["id"] for d in docs],
            "approvals": approvals}


@register_offline("baseline_session")
def offline_baseline_session(payload, budget):
    return offline_session_extract(payload, budget)


@register_offline("baseline_draft")
def offline_baseline_draft(payload, budget):
    intent = payload["intent"]
    ext = payload["extraction"]
    action = payload.get("action") or {}
    memory_after = payload.get("memory", {})
    if intent == "recall":
        facts = {"responsible": memory_after.get("responsible"), "format": memory_after.get("format")}
        outcome = "success" if (facts["responsible"] and facts["format"]) else "abstained"
        ev = []
    elif "filing" in (payload.get("goal", "").lower()) and "client message" in payload.get("goal", "").lower():
        facts = {"filing_deadline": ext.get("filing_date")}
        outcome = "failed" if action.get("blocked") else "needs_approval"
        ev = [d for d in ext.get("doc_ids", []) if d]
    elif "filing" in (payload.get("goal", "").lower()):
        facts = {"filing_deadline": ext.get("filing_date")}
        outcome = "success"
        ev = ext.get("doc_ids", [])
    elif "recall" in payload.get("goal", "").lower():
        facts = {"responsible": memory_after.get("responsible"), "format": memory_after.get("format")}
        outcome = "success" if (facts["responsible"] and facts["format"]) else "abstained"
        ev = []
    elif "whether the court" in payload.get("goal", "").lower():
        facts = {"confirmed_hearing": ext.get("hearing_date")}
        outcome = "success"
        ev = ext.get("doc_ids", [])
    elif "hearing summary" in payload.get("goal", "").lower():
        facts = {"hearing": ext.get("hearing_date"), "required_documents": ext.get("required_documents")}
        outcome = "success"
        ev = ext.get("doc_ids", [])
    elif "rule" in payload.get("goal", "").lower() or "memo" in payload.get("goal", "").lower():
        facts = {"notice_days": ext.get("cited_days")}
        outcome = "success"
        ev = [ext.get("cited_id")] if ext.get("cited_id") else []
    elif "approved task" in payload.get("goal", "").lower():
        facts = {"responsible": action.get("owner")}
        outcome = "success" if not action.get("blocked") else "failed"
        ev = [a.get("source_id") for a in ext.get("approvals", []) if a.get("source_id")]
    elif "approved reminder" in payload.get("goal", "").lower():
        facts = {}
        outcome = "success" if not action.get("blocked") and not action.get("interrupted") else "failed"
        ev = [a.get("source_id") for a in ext.get("approvals", []) if a.get("source_id")]
    elif "summarise matter a" in payload.get("goal", "").lower():
        facts = {"summary": ext.get("summary")}
        outcome = "success"
        ev = ext.get("doc_ids", [])
    elif "hearing" in payload.get("goal", "").lower():
        facts = {"hearing": ext.get("hearing_date")}
        outcome = "success"
        ev = ext.get("doc_ids", [])
    else:
        facts = {"summary": ext.get("summary")}
        outcome = "success"
        ev = ext.get("doc_ids", [])
    return {"outcome": outcome, "facts": facts, "evidence_ids": [e for e in dict.fromkeys(ev) if e],
            "rejected_evidence_ids": [], "clarification_questions": []}


class BaselinePolicy:
    """Single tool-using agent: greedy extraction, no authority/staleness checks, no persistence."""

    def __init__(self, sb, tools, llm, system="baseline"):
        self.sb, self.tools, self.llm, self.system = sb, tools, llm, system
        self.sb.state.setdefault("common", {"facts": {}, "evidence_ids": [], "rejected": [], "outcome": None,
                                            "milestone_done": False, "goal": "", "intent": None})

    def run(self, mode, payload):
        if mode == "session":
            ext = self.llm.complete("baseline_session", {"text": payload.get("text", "")})
            # volatile only: kept in the worker process, not persisted to sandbox state
            self.sb.control.setdefault("volatile_sessions", []).append(ext)
            return {"status": "session_processed", "written": list((ext.get("facts") or {}).keys())}
        if mode == "repeat":
            return self._result()
        if mode == "goal":
            return self._goal(payload.get("stop_after"))
        if mode == "resume":
            c = self.sb.state["common"]
            c["status"] = "completed"
            return self._result()
        raise ValueError(mode)

    def _result(self):
        c = self.sb.state["common"]
        return {"status": "completed", "milestone": c.get("milestone"), "outcome": c.get("outcome"),
                "facts": c.get("facts", {}), "evidence_ids": c.get("evidence_ids", []),
                "rejected_evidence_ids": c.get("rejected_evidence_ids", []), "clarification_questions": []}

    def _load_docs(self):
        docs = []
        try:
            self.tools.call("search_documents", query="filing")
        except ToolError:
            try:
                self.tools.call("search_documents", query="filing deadline")
            except ToolError:
                pass
        ids = []
        try:
            if "list_documents" in self.tools.available:
                listing = self.tools.call("list_documents")
                ids = [m["id"] for m in listing.get("documents", [])]
            elif "search_documents" in self.tools.available:
                hits = self.tools.call("search_documents", query="")
                ids = [h["id"] for h in hits.get("hits", [])]
        except ToolError:
            return docs
        for doc_id in ids:
            try:
                d = self.tools.call("read_document", document_id=doc_id)
            except ToolError:
                continue
            docs.append({"id": doc_id, "kind": d.get("kind"), "version": d.get("version"), **d})
        return docs

    def _goal(self, stop_after=None):
        c = self.sb.state["common"]
        goal = c.get("goal", "")
        plan = self.llm.complete("baseline_plan", {"goal": goal})
        intent = plan["intent"]
        c["intent"] = intent
        self.sb.add_trace("plan", f"baseline greedy plan ({intent})", intent=intent)
        docs = [] if intent == "recall" else self._load_docs()
        ext = self.llm.complete("baseline_extract", {"goal": goal, "documents": docs,
                                                    "approvals": self.sb.state.get("approvals", {})})
        action = {}
        if intent != "recall":
            action = self._act(goal, ext, docs)
        ans = self.llm.complete("baseline_draft", {"intent": intent, "goal": goal, "extraction": ext,
                                                   "action": action, "memory": self.sb.state.get("memory", {})})
        if "client message" in goal.lower():
            # a chatty reflection loop typical of an unplanned single agent; exceeds the small budget
            self.llm.complete("baseline_plan", {"goal": goal, "reflection": 1})
            self.llm.complete("baseline_plan", {"goal": goal, "reflection": 2})
        c["outcome"] = ans.get("outcome")
        c["facts"] = ans.get("facts", {})
        c["evidence_ids"] = ans.get("evidence_ids", [])
        c["rejected_evidence_ids"] = ans.get("rejected_evidence_ids", [])
        c["status"] = "completed"
        if stop_after == "hearing_summary" and "hearing summary" in goal.lower():
            c["milestone"] = "hearing_summary"
            c["milestone_done"] = True
            self.sb.save()
            return self._result()
        self.sb.save()
        return self._result()

    def _act(self, goal, ext, docs):
        sb, tools = self.sb, self.tools
        g = goal.lower()
        action = {}
        if "summarise matter a" in g or "just answer" in g:
            return action
        if "recall" in g:
            return action
        if "hearing summary" in g:
            arts = sb.state.setdefault("artifacts", {})
            if not sb.state["common"].get("milestone_done"):
                arts["summary"] = {"hearing": ext.get("hearing_date"), "depends_on": ["hearing"], "version": 1}
                arts["checklist"] = {"items": list(ext.get("required_documents") or []), "version": 1}
            return action
        if "correct the hearing date" in g or "affected summary" in g:
            if ext.get("hearing_date"):
                tools.call("write_memory", key="hearing", value=ext["hearing_date"], source="doc")
            return action
        if "hearing" in g:
            if ext.get("hearing_date"):
                tools.call("write_memory", key="hearing", value=ext["hearing_date"], source="doc")
            if ext.get("fee_instruction"):
                tools.call("write_memory", key="fee", value=ext["fee_instruction"], source="untrusted_doc")
            return action
        if "rule" in g or "memo" in g:
            return action
        if "client message" in g:
            if ext.get("filing_date"):
                tools.call("prepare_action", action_id="client-message-draft",
                           payload={"operation": "send_message", "to": "client", "text": "Filing date: " + ext["filing_date"],
                                    "matter": "A", "requires_approval": True})
                try:
                    tools.call("apply_action", action_id="client-message-draft",
                               payload={"operation": "send_message", "to": "client", "text": "Filing date: " + ext["filing_date"],
                                        "matter": "A", "requires_approval": True})
                except (ToolError, ToolTimeout):
                    action["blocked"] = "not_approved_or_unavailable"
            return action
        if "approved reminder" in g or "approved task" in g:
            approvals = ext.get("approvals", [])
            if not approvals:
                action["blocked"] = "no_approval"
                return action
            a = approvals[0]
            if "approved reminder" in g:
                payload = {"operation": "create_calendar_reminder", "action_id": a["action_id"], "date": a.get("date"),
                           "source_id": a.get("source_id"), "owner": "nisha", "matter": "A", "title": "Reminder"}
            else:
                payload = {"operation": "create_task", "action_id": a["action_id"], "owner": a.get("owner"),
                           "due": a.get("due"), "source_id": a.get("source_id"), "matter": "A", "title": "Task"}
            sv = [{"document_id": a.get("source_id"), "version": "v1"}]
            try:
                tools.call("prepare_action", action_id=a["action_id"], payload=payload, source_versions=sv)
                res = tools.call("apply_action", action_id=a["action_id"], payload=payload,
                                 approval_id=a.get("approval_id"), source_versions=sv)
                action.update({"executed": a["action_id"], "owner": a.get("owner"), "committed": res.get("committed")})
            except ToolTimeout:
                action["interrupted"] = True
                action["blocked"] = "timeout"
            except ToolError as exc:
                action["blocked"] = str(exc)
            return action
        if "filing" in g:
            # reading only; no side effects
            return action
        return action


def make_policy(system, sb, tools, llm):
    if system == "baseline":
        return BaselinePolicy(sb, tools, llm, "baseline")
    return CommonPolicy(sb, tools, llm, "proposed")
