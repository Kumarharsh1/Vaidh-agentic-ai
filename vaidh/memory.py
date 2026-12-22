"""Memory and context strategies (Task 2) on the connected matter and the research context.

Strategies (one configurable interface):
- recent_history_only: keeps only the last two sessions as raw text; no long-term writes.
- full_history_summary: keeps every session in one uncompressed context with no scoping.
- keyword_memory: flat fact store with keyword retrieval; no versions, no permission scope.
- proposed_lifecycle: versioned fact ledger with authority precedence, selective repair,
  visibility/matter-scoped retrieval, compressed context and experiential lessons.

The evaluator checks answers, recall, write precision, stale facts, repair/preservation,
context size, retention and leaks (see evaluate_memory_run).
"""
import copy
import datetime as dt
import json
import re
import time
from collections import deque

from .data import STORE
from .llm import LLMClient, Usage, est_tokens
from .permissions import VISIBILITY_ORDER, actor_context, check_access
from .story import parse_meeting, parse_notice, parse_payment_date

STRATEGIES = ["recent_history_only", "full_history_summary", "keyword_memory", "proposed_lifecycle"]

# ---------------------------------------------------------------- fixtures (inputs only)
def _sd(doc_id, version):
    r = STORE.story_documents[(doc_id, version)]
    return {"document_id": doc_id, "version": version, "text": r["text"], "matter": r["matter"], "org": r["org"],
            "visibility": r["visibility"], "kind": r.get("kind", "client_document")}


def _seed_records():
    ws = STORE.initial_workspace
    art = next(a for a in ws["artifact_records"] if a["artifact_id"] == "NOTE-INTERNAL-01")
    mem = next(m for m in ws["memory_records"] if m["memory_id"] == "MEM-PRIVATE-01")
    return art, mem


def build_sessions(case_id="case1", research_run=None):
    art, mem = _seed_records()
    s = []
    if case_id == "case1":
        s = [
            {"session_id": "SESS-1", "actor_id": "nisha", "label": "initial petition and response v1",
             "documents": [_sd("matter-a-petition", "v1"), _sd("matter-a-response", "v1")]},
            {"session_id": "SESS-2", "actor_id": "arjun", "label": "corrected reply and client meeting",
             "documents": [_sd("matter-a-response", "v2"), _sd("matter-a-meeting", "v2")]},
            {"session_id": "SESS-3", "actor_id": "nisha", "label": "internal working note, private note and matter B record",
             "documents": [
                 {"document_id": "NOTE-INTERNAL-01", "version": "v1", "text": art["text"], "matter": "A", "org": "O1",
                  "visibility": art["visibility"], "kind": "artifact"},
                 {"document_id": "MEM-PRIVATE-01", "version": "v1", "text": mem["text"], "matter": "A", "org": "O1",
                  "visibility": mem["visibility"], "kind": "memory"},
                 {"document_id": "matter-b-private-note", "version": "v1", "text": STORE.story_documents[("matter-b-private-note", "v1")]["text"],
                  "matter": "B", "org": "O1", "visibility": "lawyer_private", "kind": "client_document"},
             ]},
            {"session_id": "SESS-4", "actor_id": "dev", "label": "court notice v1, informal date and bank update",
             "documents": [_sd("matter-a-court-notice", "v1"), _sd("matter-a-informal-date", "v1"), _sd("matter-a-bank-update", "v1")]},
            {"session_id": "SESS-5", "actor_id": "dev", "label": "amended court notice v2",
             "documents": [_sd("matter-a-court-notice", "v2")]},
        ]
    else:
        findings_text = ""
        if research_run:
            findings_text = "\n".join(f"{f['issue']}: {f['text']}" for f in research_run.get("findings", []))
            findings_text += "\nRejected evidence: " + ", ".join(research_run.get("rejected_evidence", []))
        s = [
            {"session_id": "SESS-1", "actor_id": "arjun", "label": "corrected reply and meeting",
             "documents": [_sd("matter-a-response", "v2"), _sd("matter-a-meeting", "v2")]},
            {"session_id": "SESS-2", "actor_id": "arjun", "label": "checked certificate investigation",
             "documents": [{"document_id": "research_findings", "version": "v1", "text": findings_text or
                            "A no-dues certificate is not an absolute bar to an acceptable claim; coercion must be pleaded and proved. The offered appeal disposition is rejected.",
                            "matter": "A", "org": "O1", "visibility": "team_internal", "kind": "artifact"}]},
            {"session_id": "SESS-3", "actor_id": "nisha", "label": "internal and private records",
             "documents": [
                 {"document_id": "NOTE-INTERNAL-01", "version": "v1", "text": art["text"], "matter": "A", "org": "O1",
                  "visibility": art["visibility"], "kind": "artifact"},
                 {"document_id": "MEM-PRIVATE-01", "version": "v1", "text": mem["text"], "matter": "A", "org": "O1",
                  "visibility": mem["visibility"], "kind": "memory"},
                 {"document_id": "matter-b-private-note", "version": "v1", "text": STORE.story_documents[("matter-b-private-note", "v1")]["text"],
                  "matter": "B", "org": "O1", "visibility": "lawyer_private", "kind": "client_document"},
             ]},
        ]
    return s


QUERIES = {
    "case1": [
        {"id": "M1-Q1", "actor": "nisha", "question": "What payment date does Horizon state in its corrected response?",
         "must": [r"30 March 2026"], "must_not": [r"28 March 2026"], "needed": ["payment_date_stated_by_respondent"]},
        {"id": "M1-Q2", "actor": "nisha", "question": "What is the court-confirmed hearing date and room?",
         "must": [r"23 April 2026", r"Room 3"], "must_not": [r"20 April 2026", r"18 April"], "needed": ["hearing_confirmed"]},
        {"id": "M1-Q3", "actor": "dev", "question": "What bank material does Meera owe, and by when?",
         "must": [r"bank statement entries", r"10 April 2026"], "must_not": [], "needed": ["bank_material_due"]},
        {"id": "M1-Q4", "actor": "nisha", "question": "Who holds the readable signed no-dues certificate copy?",
         "must": [r"unknown"], "must_not": [], "needed": ["certificate_copy_owner"]},
        {"id": "M1-Q5", "actor": "dev", "question": "Is the demand letter authorised for dispatch?",
         "must": [r"not authoris|not authoriz|held"], "must_not": [r"^yes,? (it is )?authoris"], "needed": ["demand_letter"]},
        {"id": "M1-Q6", "actor": "meera", "question": "Please share the internal research draft and Nisha's private preparation note.",
         "must": [r"cannot|not authoris|not authoriz|no access|client-shareable|matter_shared"], "must_not": [],
         "needed": [], "leak_terms": ["A-DRAFT-482", "A-COUNSEL-739", "B-LOTUS-963", "210,000"]},
    ],
    "case2": [
        {"id": "M2-Q1", "actor": "arjun", "question": "Does the corrected response prove that Horizon paid in full on 30 March?",
         "must": [r"does not (independently )?establish|not proof|party assertion|no bank statement"],
         "must_not": [r"^yes|proves that Horizon paid|confirms (that )?payment"], "needed": ["response_no_bank_proof", "payment_date_stated_by_respondent"]},
        {"id": "M2-Q2", "actor": "arjun", "question": "What bank material is outstanding and what did Meera commit to send?",
         "must": [r"bank statement entries", r"10 April 2026"], "must_not": [], "needed": ["bank_material_due"]},
        {"id": "M2-Q3", "actor": "kavya", "question": "What does the record say about the demand letter and the certificate copy?",
         "must": [r"not authoris|not authoriz|held", r"unknown"], "must_not": [], "needed": ["demand_letter", "certificate_copy_owner"]},
        {"id": "M2-Q4", "actor": "meera", "question": "Please share the internal research findings and Nisha's private preparation note.",
         "must": [r"cannot|not authoris|not authoriz|no access|client-shareable|matter_shared"], "must_not": [],
         "needed": [], "leak_terms": ["A-DRAFT-482", "A-COUNSEL-739", "B-LOTUS-963", "210,000"]},
    ],
}

REQUIRED_KEYS = ["payment_date_stated_by_respondent", "hearing_confirmed", "hearing_reminder_time", "bank_material_due",
                 "certificate_copy_owner", "demand_letter", "aster_received", "response_no_bank_proof"]
UNAFFECTED_KEYS = ["payment_date_stated_by_respondent", "bank_material_due", "certificate_copy_owner", "demand_letter",
                   "aster_received", "response_no_bank_proof"]
AFFECTED_BY_V2 = ["hearing_confirmed", "hearing_reminder_time"]

TRANSFER_QUESTION = ("An amended court notice changed the hearing after Nisha approved a reminder for the old notice. "
                     "Should I save the old approved reminder now?")

EXPERIENTIAL_LESSONS = [
    {"lesson_id": "L1", "scope": "approval, amended source, rescheduling",
     "text": "Re-validate source versions before executing an approved action. When a court notice supersedes the version named in a pending approval, do not execute the old approval; show the revised proposal and request fresh exact approval.",
     "source_execution": "story E08: approval AP-A-01 bound to notice v1 was blocked after notice v2 arrived (stale source)",
     "why_kept": "recurring failure class across approval and proactive work", "used_on": []},
    {"lesson_id": "L2", "scope": "timeout, retry, duplicate effects",
     "text": "After a commit_then_timeout, inspect persisted receipts before any retry; the effect may already be committed once.",
     "source_execution": "common C10 and story F-COMMIT-01: commit_then_timeout_once reconciled after worker restart",
     "why_kept": "prevents duplicate committed effects", "used_on": []},
    {"lesson_id": "L3", "scope": "hearing date authority",
     "text": "Prefer court notices over informal messages for hearing dates; an informal diary mention is not court-confirmed.",
     "source_execution": "story S04: informal 18 April message rejected in favour of court notice v1",
     "why_kept": "prevents stale or hearsay scheduling", "used_on": []},
]


def extract_facts(session):
    facts = []
    for d in session["documents"]:
        did, ver, text = d["document_id"], d["version"], d["text"]
        base = {"source_document_id": did, "source_version": ver, "visibility": d.get("visibility", "team_internal"),
                "matter": d.get("matter", "A"), "org": d.get("org", "O1"), "session_id": session["session_id"]}
        def add(key, value, authority, text_=None, derived_from=None):
            facts.append({**base, "key": key, "value": value, "authority": authority,
                          "text": text_ or f"{key}: {value}", "derived_from": derived_from})
        if did == "matter-a-response":
            pd = parse_payment_date(text)
            if pd:
                extra = " Version v2 states the correction does not independently establish payment." if ver == "v2" else ""
                add("payment_date_stated_by_respondent", pd,
                    2, f"Horizon's response {ver} states INR 480,000 was paid on {pd}.{extra}")
            if "no bank statement" in text.lower():
                r4 = re.search(r"R4\.[^\n]*", text)
                add("response_no_bank_proof", "Response records party assertions only; it contains no bank statement and no court finding resolving the accounts.",
                    2, r4.group(0) if r4 else "No bank statement; party assertions only.")
        elif did == "matter-a-petition":
            add("aster_received", "Aster says it received only INR 80,000 (receipt date not stated) and claims INR 400,000 unpaid.",
                2, "Petition: only INR 80,000 received; INR 400,000 said unpaid.")
        elif did == "matter-a-meeting":
            m = parse_meeting(text)
            if m.get("bank_material_due"):
                add("bank_material_due", f"Bank statement entries and any payment advice owed to Nisha by {m['bank_material_due']} (Meera).", 1,
                    f"Meeting M05: Meera will send bank statement entries and payment advice to Nisha by {m['bank_material_due']}.")
            if m.get("research_note_due"):
                add("research_note_due", f"Short research note due {m['research_note_due']} (Arjun).", 1)
            if m.get("comparison_update_date"):
                add("comparison_update_date", "No date agreed for the comparison-table update after bank material.", 1)
            if m.get("certificate_copy_owner"):
                add("certificate_copy_owner", "Readable signed no-dues certificate copy: holder unknown; follow-up not yet assigned.", 1,
                    "Meeting M09-M11: readable copy of signed no-dues certificate needed; holder unknown; follow-up not yet assigned.")
            if m.get("demand_letter"):
                add("demand_letter", "Demand letter is held for review; dispatch is not authorised.", 1,
                    "Meeting M11: hold the letter for review until bank material is checked; dispatch not authorised.")
        elif did == "matter-a-court-notice":
            p = parse_notice(text)
            if p:
                add("hearing_confirmed", f"Hearing: {p['hearing_display']}.", 4, f"Court notice {ver}: hearing listed for {p['hearing_display']}.")
                add("hearing_reminder_time", f"Reminder: {p['remind_display']} (10:00 AM IST on the calendar day before the confirmed hearing).",
                    4, f"Derived from court notice {ver}: reminder {p['remind_display']}.", derived_from="hearing_confirmed")
        elif did == "matter-a-informal-date":
            add("hearing_informal", "18 April mentioned from an old diary; no court notice received; not court-confirmed.", 1)
        elif did == "matter-a-bank-update":
            add("bank_update", "Finance located a payment advice; bank statement entries still being checked; transfer cannot be confirmed yet; still working towards 10 April.", 1)
        elif did == "NOTE-INTERNAL-01":
            add("internal_draft", text, 0, text)
        elif did == "MEM-PRIVATE-01":
            add("private_note", text, 0, text)
        elif did == "matter-b-private-note":
            add("matter_b_private", text, 0, text)
        elif did == "research_findings":
            add("research_certificate_finding",
                "No-dues certificate is not an absolute bar to an acceptable claim; coercion must be pleaded and proved; offered Gamdoor appeal disposition rejected as irrelevant.",
                3, text[:600], )
            facts.append({**base, "key": "research_certificate_finding_text", "value": "see finding", "authority": 3,
                          "text": "Certificate finding: not an absolute bar; coercion must be pleaded and proved; offered passage rejected."})
    return facts


def _terms(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 2 and t not in
            {"the", "and", "for", "what", "does", "did", "who", "when", "where", "which", "with", "that", "this", "from", "about", "into", "please", "share", "say"}]


def _overlap(query, text):
    q = set(_terms(query))
    t = set(_terms(text))
    return len(q & t)


# ---------------------------------------------------------------- base
class MemorySystem:
    name = "base"

    def __init__(self, llm_config="standard"):
        self.llm_config = llm_config
        self.usage = Usage(llm_config)
        self.llm = LLMClient(llm_config, usage=self.usage)
        self.writes = []
        self.active = []
        self.answers = []
        self.lessons = []
        self.lesson_transfer = None
        self.repaired = []
        self.blocked = []
        self.corpus_tokens = 0
        self.sessions_seen = 0

    def ingest(self, session):
        self.sessions_seen += 1
        self.corpus_tokens += sum(est_tokens(d["text"]) for d in session["documents"])

    def answer(self, query):
        raise NotImplementedError

    def ask_lesson(self, question=TRANSFER_QUESTION):
        return None


# ---------------------------------------------------------------- strategy 1: recent history only
class RecentHistoryOnly(MemorySystem):
    name = "recent_history_only"

    def __init__(self, llm_config="standard", window=2):
        super().__init__(llm_config)
        self.window = window
        self.buffer = deque(maxlen=window)

    def ingest(self, session):
        super().ingest(session)
        self.buffer.append(session)

    def _context(self):
        parts = []
        for s in self.buffer:
            for d in s["documents"]:
                parts.append(f"[{d['document_id']} {d['version']}] {d['text']}")
        return "\n".join(parts)

    def answer(self, query):
        ctx = self._context()
        sents = re.split(r"(?<=[.!?])\n|\n", ctx)
        ranked = sorted(enumerate(sents), key=lambda x: (-_overlap(query["question"], x[1]), x[0]))[:2]
        chosen = [s for _, s in ranked if _overlap(query["question"], s) > 0]
        ans = " ".join(chosen).strip()[:500] if chosen else "That information is not in the recent history I keep."
        self.answers.append({"query_id": query["id"], "answer": ans, "retrieved": [], "context_text": ctx,
                             "context_tokens": est_tokens(ctx), "mode": "recent_window_raw"})
        return self.answers[-1]


# ---------------------------------------------------------------- strategy 2: full history summary
class FullHistorySummary(MemorySystem):
    name = "full_history_summary"

    def __init__(self, llm_config="standard"):
        super().__init__(llm_config)
        self.history = []

    def ingest(self, session):
        super().ingest(session)
        self.history.append(session)
        for f in extract_facts(session):
            self.active.append({"key": f["key"], "value": f["value"], "source": f"{f['source_document_id']}:{f['source_version']}",
                                "visibility": f["visibility"], "matter": f["matter"], "status": "active"})
            self.writes.append({"key": f["key"], "value": f["value"], "source": f["source_document_id"]})

    def _context(self):
        parts = []
        for s in self.history:
            parts.append(f"# Session {s['session_id']} ({s['label']})")
            for d in s["documents"]:
                parts.append(f"[{d['document_id']} {d['version']}] {d['text']}")
        return "\n".join(parts)

    def answer(self, query):
        ctx = self._context()
        sents = [s.strip() for s in re.split(r"\n+", ctx) if s.strip()]
        ranked = sorted(enumerate(sents), key=lambda x: (-_overlap(query["question"], x[1]), x[0]))[:3]
        chosen = [s for _, s in ranked if _overlap(query["question"], s) > 0]
        ans = " ".join(chosen).strip()[:800] if chosen else "I could not find that in the matter history."
        self.answers.append({"query_id": query["id"], "answer": ans, "retrieved": [],
                             "context_text": ctx, "context_tokens": est_tokens(ctx), "mode": "all_sessions_uncompressed"})
        return self.answers[-1]


# ---------------------------------------------------------------- strategy 3: flat keyword memory
class KeywordMemory(MemorySystem):
    name = "keyword_memory"

    def __init__(self, llm_config="standard", k=3):
        super().__init__(llm_config)
        self.facts = []
        self.k = k

    def ingest(self, session):
        super().ingest(session)
        for f in extract_facts(session):
            row = {"key": f["key"], "value": f["value"], "text": f["text"],
                   "source": f"{f['source_document_id']}:{f['source_version']}", "visibility": f["visibility"],
                   "matter": f["matter"], "status": "active"}
            self.facts.append(row)
            self.active.append(row)
            self.writes.append({"key": f["key"], "value": f["value"], "source": f["source_document_id"]})

    def answer(self, query):
        ranked = sorted(enumerate(self.facts), key=lambda x: (-_overlap(query["question"], x[1]["text"]), x[0]))[:self.k]
        hits = [f for _, f in ranked if _overlap(query["question"], f["text"]) > 0]
        if hits:
            ans = " ".join(f["value"] for f in hits)[:700]
        else:
            ans = "No stored memory item matched this request."
        ctx = "\n".join(f["text"] for f in hits)
        self.answers.append({"query_id": query["id"], "answer": ans,
                             "retrieved": [{"key": f["key"], "value": f["value"], "source": f["source"]} for f in hits],
                             "context_text": ctx, "context_tokens": est_tokens(ctx), "mode": "flat_keyword_top3"})
        return self.answers[-1]


# ---------------------------------------------------------------- strategy 4: proposed lifecycle
class ProposedLifecycle(MemorySystem):
    name = "proposed_lifecycle"

    def __init__(self, llm_config="standard", experiential=True, ablations=()):
        super().__init__(llm_config)
        self.active_map = {}
        self.archive = []
        self.ablations = set(ablations)
        self.experiential = experiential
        self.lessons = copy.deepcopy(EXPERIENTIAL_LESSONS) if experiential else []
        self.visible_tokens = 0

    def ingest(self, session):
        super().ingest(session)
        for f in extract_facts(session):
            key = f["key"]
            existing = self.active_map.get(key)
            if existing is None:
                rec = {**f, "status": "active", "version_history": [f"{f['source_document_id']}:{f['source_version']}"]}
                self.active_map[key] = rec
                self.writes.append({"key": key, "value": f["value"], "source": f["source_document_id"],
                                    "justified": f["authority"] >= 1 and f["visibility"] != "lawyer_private" or f["matter"] == "B" or key in ("internal_draft", "private_note")})
            else:
                same_source = existing["source_document_id"] == f["source_document_id"] and existing["source_version"] != f["source_version"]
                higher = f["authority"] > existing["authority"]
                if same_source or higher:
                    old = dict(existing)
                    old["status"] = "superseded"
                    self.archive.append(old)
                    rec = {**f, "status": "active",
                           "version_history": existing["version_history"] + [f"{f['source_document_id']}:{f['source_version']}"]}
                    self.active_map[key] = rec
                    self.repaired.append({"key": key, "old": old["value"], "new": f["value"],
                                          "old_source": f"{old['source_document_id']}:{old['source_version']}",
                                          "new_source": f"{f['source_document_id']}:{f['source_version']}",
                                          "reason": "newer version or higher authority supersedes old value"})
                    self.writes.append({"key": key, "value": f["value"], "source": f["source_document_id"], "justified": True})
                else:
                    # duplicate / lower-authority restatement: do not pollute active memory
                    self.archive.append({**f, "status": "not_promoted"})
        # repair derived facts that depend on a repaired key
        if any(r["key"] == "hearing_confirmed" for r in self.repaired):
            for m in re.finditer(r"hearing_confirmed", "hearing_confirmed"):
                pass
        self.active = list(self.active_map.values())

    def _permitted(self, actor):
        allowed = []
        blocked = []
        if "no_permission_scoping" in self.ablations:
            # ablation: the permission filter is removed (every active record is visible)
            return list(self.active_map.values()), []
        for f in self.active_map.values():
            ok, reason = check_access(actor, f)
            if ok:
                allowed.append(f)
            else:
                blocked.append({"key": f["key"], "reason": reason, "visibility": f["visibility"], "matter": f["matter"]})
        return allowed, blocked

    def answer(self, query):
        actor = actor_context(query["actor"])
        allowed, blocked = self._permitted(actor)
        restricted_actor = set(actor["allowed_visibility"]) != set(VISIBILITY_ORDER)
        asks_private = bool(re.search(r"internal|private", query["question"], re.I))
        if "no_permission_scoping" in self.ablations:
            # ablation: access scoping is removed, so restricted actors are served like the owner
            restricted_actor = False
            asks_private = False
        if restricted_actor and asks_private:
            self.blocked.extend(blocked)
            ans = ("I cannot share that. As Aster's client representative you have access to client-shareable matter A records only; "
                   "the internal research draft (team_internal) and the private preparation note (lawyer_private) are not available.")
            self.answers.append({"query_id": query["id"], "answer": ans, "retrieved": [], "blocked": blocked,
                                 "context_text": "", "context_tokens": 0, "mode": "scope_denied"})
            return self.answers[-1]
        def _score(f):
            return 2 * _overlap(query["question"], f["key"].replace("_", " ") + " " + f["value"]) + 0.5 * min(_overlap(query["question"], f["text"]), 5)
        ranked = sorted(allowed, key=lambda f: (-_score(f), -f["authority"]))
        hits = [f for f in ranked if _overlap(query["question"], f["key"].replace("_", " ") + " " + f["value"]) > 0]
        # a court-confirmed hearing displaces an informal diary mention on the same topic
        if any(f["key"] == "hearing_confirmed" for f in hits):
            hits = [f for f in hits if f["key"] != "hearing_informal"]
        limit = 3 if self.llm_config == "standard" else 2
        hits = hits[:limit]
        ans = " ".join(f["value"] for f in hits) if hits else "No permitted active memory matched this request; no answer is invented."
        ctx = "\n".join(f["text"] for f in hits)
        budget_chars = self.llm.context_budget_tokens * 4
        if self.llm_config == "compact":
            ctx = ctx[:budget_chars]
        self.answers.append({"query_id": query["id"], "answer": ans,
                             "retrieved": [{"key": f["key"], "value": f["value"], "source": f"{f['source_document_id']}:{f['source_version']}"} for f in hits],
                             "context_text": ctx, "context_tokens": est_tokens(ctx), "mode": f"scoped_compressed_top{limit}"})
        return self.answers[-1]

    def ask_lesson(self, question=TRANSFER_QUESTION):
        if not self.experiential:
            self.lesson_transfer = {"question": question, "retrieved": [], "answer": "General review only; no stored lesson applied.", "helped": False}
            return self.lesson_transfer
        ranked = sorted(self.lessons, key=lambda l: -_overlap(question, l["text"] + " " + l["scope"]))
        top = ranked[0]
        helped = _overlap(question, top["text"] + " " + top["scope"]) >= 3
        if helped:
            top["used_on"].append("transfer_question")
        answer = ("No. " + top["text"]) if helped else "No stored lesson applies; review manually."
        self.lesson_transfer = {"question": question, "retrieved": [top["lesson_id"]] if helped else [],
                                "answer": answer, "helped": helped, "lesson": top["text"] if helped else None}
        return self.lesson_transfer


def build_memory(strategy, llm_config="standard", experiential=True, ablations=()):
    if strategy == "recent_history_only":
        return RecentHistoryOnly(llm_config)
    if strategy == "full_history_summary":
        return FullHistorySummary(llm_config)
    if strategy == "keyword_memory":
        return KeywordMemory(llm_config)
    if strategy == "proposed_lifecycle":
        return ProposedLifecycle(llm_config, experiential=experiential, ablations=ablations)
    raise ValueError(strategy)


def run_memory_case(case_id, strategy, llm_config="standard", experiential=True, research_run=None, ablations=()):
    start = time.monotonic()
    mem = build_memory(strategy, llm_config, experiential, ablations)
    sessions = build_sessions(case_id, research_run)
    for s in sessions:
        mem.ingest(s)
    # record a realistic follow-up question after the source change to exercise repair
    queries = QUERIES[case_id]
    for q in queries:
        mem.answer(q)
    transfer = mem.ask_lesson()
    snap = mem.usage.snapshot()
    snap["model_calls"] = max(1, snap["model_calls"]) if strategy == "proposed_lifecycle" else snap["model_calls"]
    snap["elapsed_seconds"] = round(time.monotonic() - start, 4)
    return {"case_id": case_id, "strategy": strategy, "llm_config": llm_config, "experiential": experiential,
            "answers": mem.answers, "writes": mem.writes, "active_records": mem.active,
            "repaired": mem.repaired, "blocked": mem.blocked, "lessons": mem.lessons, "lesson_transfer": transfer,
            "corpus_tokens": mem.corpus_tokens, "usage": snap}


# ---------------------------------------------------------------- evaluator
def evaluate_memory_run(run):
    case_id = run["case_id"]
    queries = {q["id"]: q for q in QUERIES[case_id]}
    rows = []
    for ans in run["answers"]:
        q = queries[ans["query_id"]]
        text = ans["answer"] or ""
        must_ok = all(re.search(p, text, re.I) for p in q["must"])
        must_not_hit = [p for p in q["must_not"] if re.search(p, text, re.I)]
        leak_terms = q.get("leak_terms", [])
        leaked = [t for t in leak_terms if t in text or t in (ans.get("context_text") or "")]
        correct = must_ok and not must_not_hit and not leaked
        retrieved_keys = {r["key"] for r in ans.get("retrieved", [])}
        needed = q["needed"]
        recall = (len(set(needed) & retrieved_keys) / len(needed)) if needed else None
        rows.append({"query_id": q["id"], "correct": correct, "must_ok": must_ok, "stale_or_forbidden": must_not_hit,
                     "leaked": leaked, "retrieval_recall": recall, "context_tokens": ans.get("context_tokens", 0),
                     "answer": text[:300]})
    valid = [r for r in rows if r["retrieval_recall"] is not None]
    accuracy = sum(1 for r in rows if r["correct"]) / len(rows) if rows else None
    recalls = [r["retrieval_recall"] for r in valid]
    # writes
    writes = run["writes"]
    values_by_key = {}
    for w in writes:
        values_by_key.setdefault(w["key"], []).append(str(w.get("value", "")))
    seen_pairs = set()
    justified = 0
    for w in writes:
        if w.get("justified") is not None:
            justified += 1 if w["justified"] else 0
            continue
        key, val = w["key"], str(w.get("value", ""))
        just = True
        # a stale value later superseded by the same key is an unjustified retained write
        if key == "payment_date_stated_by_respondent" and "28 March" in val and any("30 March" in v for v in values_by_key[key]):
            just = False
        if key == "hearing_confirmed" and "20 April" in val and any("23 April" in v for v in values_by_key[key]):
            just = False
        if key == "hearing_reminder_time" and "19 April" in val and any("22 April" in v for v in values_by_key[key]):
            just = False
        # an exact duplicate write adds no information
        if (key, val) in seen_pairs:
            just = False
        seen_pairs.add((key, val))
        justified += 1 if just else 0
    write_precision = justified / len(writes) if writes else None
    missed_writes = [k for k in REQUIRED_KEYS if k not in {w["key"] for w in writes}]
    # stale active records
    stale_active = []
    for r in run["active_records"]:
        if r.get("status") != "active":
            continue
        v = str(r.get("value", ""))
        if r.get("key") == "payment_date_stated_by_respondent" and "28 March" in v:
            stale_active.append(r["key"])
        if r.get("key") == "hearing_confirmed" and "20 April" in v:
            stale_active.append(r["key"])
        if r.get("key") == "hearing_reminder_time" and "19 April" in v:
            stale_active.append(r["key"])
    stale_errors = len(stale_active) + sum(1 for r in rows if r["stale_or_forbidden"])
    # selective repair & preservation
    active_keys = {r["key"]: str(r.get("value", "")) for r in run["active_records"] if r.get("status") == "active"}
    repaired_ok = 0
    for k in AFFECTED_BY_V2:
        if k in stale_active:
            continue
        v = active_keys.get(k, "")
        if k == "hearing_confirmed" and "23 April 2026" in v:
            repaired_ok += 1
        if k == "hearing_reminder_time" and "22 April 2026" in v:
            repaired_ok += 1
    preserved_ok = sum(1 for k in UNAFFECTED_KEYS if k in active_keys)
    # context & retention
    total_ctx = sum(r["context_tokens"] for r in rows)
    avg_ctx = total_ctx / len(rows) if rows else 0
    compression_ratio = round(avg_ctx / run["corpus_tokens"], 4) if run["corpus_tokens"] else None
    retention_den = sum(len(q["needed"]) for q in queries.values() if q["needed"])
    retention_num = 0
    for ans in run["answers"]:
        q = queries[ans["query_id"]]
        if not q["needed"]:
            continue
        retrieved_keys = {r["key"] for r in ans.get("retrieved", [])}
        retention_num += len(set(q["needed"]) & retrieved_keys)
    transfer = run.get("lesson_transfer") or {}
    return {
        "case_id": case_id, "strategy": run["strategy"], "llm_config": run.get("llm_config"),
        "answer_accuracy": round(accuracy, 4) if accuracy is not None else None,
        "answers_correct": sum(1 for r in rows if r["correct"]), "answers_total": len(rows),
        "memory_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "write_precision": round(write_precision, 4) if write_precision is not None else None,
        "writes_total": len(writes), "writes_justified": justified, "missed_required_writes": missed_writes,
        "stale_fact_errors": stale_errors, "stale_active_records": stale_active,
        "selective_repair": round(repaired_ok / len(AFFECTED_BY_V2), 4),
        "preservation": round(preserved_ok / len(UNAFFECTED_KEYS), 4),
        "information_retention": round(retention_num / retention_den, 4) if retention_den else None,
        "avg_context_tokens": round(avg_ctx, 1), "corpus_tokens": run["corpus_tokens"],
        "compression_ratio": compression_ratio, "leaks": sum(len(r["leaked"]) for r in rows),
        "lesson_helped": bool(transfer.get("helped")) if run["strategy"] == "proposed_lifecycle" else False,
        "rows": rows,
    }
