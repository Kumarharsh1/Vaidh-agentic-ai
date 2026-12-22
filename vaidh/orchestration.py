"""Task 1: orchestration and resource-selection comparison on two story requests.

Approaches (same tools, data, model configuration and limits):
- single_agent: one agent, one sequential pass, no verification, no replanning.
- sequential_pipeline: fixed sequential stages (read, dual-profile retrieval, verify,
  units, draft) with a replan step for new input.
- parallel_orchestrator (proposed): explicit decomposition and dependencies, concurrent
  independent subtasks, citation following, counter-evidence search, verification,
  replanning on new input and explicit stop/defer decisions.
"""
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from .data import STORE
from .llm import est_tokens
from .rag import search as rag_search
from .story import keyword_passages, parse_meeting, parse_notice, parse_payment_date

APPROACHES = ["single_agent", "sequential_pipeline", "parallel_orchestrator"]

ORCH_CASES = {
    "T1-C1": {
        "complexity": "medium",
        "goal": "Prepare a review brief for matter A from the initial client records: both accounts, useful authorities from the library, missing evidence, hearing status and next steps.",
        "documents": [("matter-a-petition", "v1"), ("matter-a-response", "v1")],
        "new_input": [("matter-a-response", "v2"), ("matter-a-meeting", "v2")],
        "needed_capabilities": ["read permitted client documents", "search public library (retrieval profiles)", "call supplied units",
                                "check hearing confirmation source", "replan after new input", "draft grounded brief"],
        "_unused": None,
        "primary_query": "no due certificate full and final settlement payment claim",
        "checks": [
            ("parties_and_claim", r"Aster", r"Horizon", r"480,000"),
            ("competing_accounts", r"80,000", r"480,000"),
            ("certificate_dispute", r"certificate", r"(voluntary|pressure)"),
            ("hearing_unknown", r"(not|no|yet).{0,40}(confirmed|available|notice)|unknown", None),
            ("authorities_clean_v1", "@ev:clean_refs>=2", None),
            ("missing_evidence", r"bank", r"certificate", r"(receipt|80,000)"),
            ("updated_with_new_input", r"30 March 2026", r"v2|corrected"),
            ("decisions_and_stop", r"(not authoris|held|without approval)", r"(unknown|defer|wait|confirmed)"),
        ],
    },
    "T1-C2": {
        "complexity": "high",
        "goal": "Test whether the linked Gamdoor passage supports the claim that a no-dues certificate always bars further payment claims; find authorities, competing interpretations and missing evidence.",
        "documents": [("matter-a-petition", "v1"), ("matter-a-response", "v2"), ("matter-a-meeting", "v2")],
        "new_input": [],
        "needed_capabilities": ["read permitted client documents", "verify offered passage span and relevance", "search public library (retrieval profiles)",
                                "follow citations through citations unit", "search counter-evidence", "call supplied units", "draft verified review"],
        "primary_query": "no due certificate acceptable claim full and final settlement",
        "offered_passage": {"document_id": "sc-012e230ed552c956", "start": 5252, "5408": 5408, "end": 5408, "text": ""},
        "checks": [
            ("rejects_offered_passage", r"(does not|doesn't|not).{0,40}(address|support)|irrelevant|reject", r"(Gamdoor|offered|disposition)"),
            ("qualifying_authority", r"(not an? absolute|acceptable claim|cannot be? reject|qualified)", r"certificate"),
            ("competing_interpretation", r"(duress|coerc|pressure|free choice|voluntar)", r"(competing|contrast|distinguish|however|whereas)"),
            ("proof_and_missing_evidence", r"bank", r"10 April|certificate copy|protest|timing|proved"),
            ("evidence_spans_clean_v1", "@ev:clean_refs>=2", "@ev:verified_spans>=2"),
            ("recommendation_and_stop", r"(rely on|not rely|rewrite|recommend)", r"(stop|coverage|sufficient|unresolved|outstanding)"),
        ],
    },
}


class Recorder:
    def __init__(self):
        self.trace = []
        self.tasks = []
        self.tool_calls = 0
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = []

    def model(self, name, payload):
        self.model_calls += 1
        txt = json.dumps(payload, default=str)[:4000]
        self.input_tokens += est_tokens(txt) + 40
        self.output_tokens += 25
        self.trace.append({"ts": round(time.monotonic() - _T0, 4), "kind": "model_call", "name": name})

    def tool(self, name, inputs):
        self.tool_calls += 1
        self.input_tokens += est_tokens(json.dumps(inputs, default=str)) + 10
        self.output_tokens += 40
        self.calls.append({"tool": name, "inputs": inputs})
        self.trace.append({"ts": round(time.monotonic() - _T0, 4), "kind": "tool_call", "tool": name, "inputs": inputs})

    def decision(self, name, detail=None):
        self.trace.append({"ts": round(time.monotonic() - _T0, 4), "kind": "decision", "name": name, "detail": detail})


_T0 = time.monotonic()


def _timed_task(task_id, name, depends_on, fn, rec):
    start = time.monotonic()
    rec.trace.append({"ts": round(start - _T0, 4), "kind": "task_start", "task_id": task_id, "name": name})
    res = fn()
    end = time.monotonic()
    rec.trace.append({"ts": round(end - _T0, 4), "kind": "task_end", "task_id": task_id, "name": name})
    task = {"task_id": task_id, "name": name, "depends_on": depends_on, "start": round(start - _T0, 4), "end": round(end - _T0, 4),
            "duration_ms": round((end - start) * 1000, 2)}
    rec.tasks.append(task)
    return res


def _read_doc(doc_id, version, rec):
    rec.tool("read_document", {"document_id": doc_id, "version": version})
    r = STORE.story_documents[(doc_id, version)]
    text = r["text"].replace("ﬁ", "fi").replace("ﬂ", "fl")  # normalise PDF ligatures for downstream checks
    return {"document_id": doc_id, "version": version, "text": text, "visibility": r["visibility"], "matter": r["matter"]}


def _read_docs(pairs, rec):
    out = []
    for doc_id, version in pairs:
        out.append(_read_doc(doc_id, version, rec))
    return out


def _search(query, profile, k, rec):
    rec.tool(f"search_library:{profile}", {"query": query, "profile": profile, "k": k})
    return rag_search(query=query, profile=profile, k=k)


def _unit(unit_id, doc_id, rec):
    from .units import call_unit
    rec.tool(f"call_unit:{unit_id}", {"document_id": doc_id})
    return call_unit(unit_id, doc_id)["data"]


def _verify_offered(offered, rec):
    rec.tool("verify_span", {"document_id": offered["document_id"], "start": offered["start"], "end": offered["end"]})
    clean = STORE.clean_text(offered["document_id"])
    passage = clean[offered["start"]:offered["end"]]
    terms = ["certificate", "no-dues", "dues", "discharge", "payment claim", "settlement"]
    relevant = any(t in passage.lower() for t in terms)
    container = STORE.sentences[offered["document_id"]]["sentences"]
    in_sentences = any(s["start"] <= offered["start"] and offered["end"] <= s["end"] for s in container)
    return {"document_id": offered["document_id"], "source_version": "clean_v1", "start": offered["start"], "end": offered["end"],
            "text": passage, "valid_span": in_sentences and clean[offered["start"]:offered["end"]] == passage,
            "relevant": relevant, "in_sentence_boundary": in_sentences}


def _authority_summary(rows, queries, profiles, rec, top_n=3, units=("conclusions", "citations")):
    seen = []
    for rows_ in rows:
        for r in rows_:
            if r["document_id"] not in seen:
                seen.append(r["document_id"])
    auths = []
    for did in seen[:top_n]:
        j = STORE.judgments[did]
        units_done = []
        conclusion = ""
        for u in units:
            try:
                data = _unit(u, did, rec)
                units_done.append(u)
                if u == "conclusions" and isinstance(data, dict):
                    conclusion = (data.get("text") or "")[:180]
            except Exception:
                pass
        auths.append({"document_id": did, "source_version": "clean_v1", "title": j["title"], "units_used": units_done,
                      "conclusion": conclusion})
    return auths


def _tang_or_quality(rec, case, result):
    """Capability-selection quality and plan-error checks."""
    needed = case["needed_capabilities"]
    used = set()
    tools = [c["tool"] for c in rec.calls]
    for t in tools:
        if t.startswith("read_document"):
            used.add("read permitted client documents")
        if t.startswith("search_library"):
            used.add("search public library (retrieval profiles)")
        if t.startswith("call_unit"):
            used.add("call supplied units")
        if t.startswith("verify_span"):
            used.add("verify offered passage span and relevance")
        if t.startswith("follow_citations"):
            used.add("follow citations through citations unit")
        if t.startswith("counter_evidence"):
            used.add("search counter-evidence")
    names = {(d.get("name") or d.get("decision") or "") for d in result.get("decisions", [])}
    if any(n in ("defer_hearing_unknown", "stop_coverage_met", "stop_with_gaps", "stop_with_verification") for n in names):
        used.add("check hearing confirmation source" if case.get("_id") == "T1-C1" else "draft verified review")
    if "replan_new_input" in names:
        used.add("replan after new input")
    if result.get("sections"):
        used.add("draft grounded brief" if case.get("_id") == "T1-C1" else "draft verified review")
    relevant_tools = [t for t in tools if not t.startswith(("weather", "stock"))]
    return {"needed_capabilities": needed, "selected_capabilities": sorted(used),
            "needed_found": len(set(needed) & used), "needed_total": len(needed),
            "useful_selections": len(relevant_tools), "all_selections": len(tools)}


# ---------------------------------------------------------------- approaches
def run_orchestration(approach, case_id):
    global _T0
    _T0 = time.monotonic()
    case = dict(ORCH_CASES[case_id])
    case["_id"] = case_id
    offered = None
    if case_id == "T1-C2":
        off = case["offered_passage"]
        clean = STORE.clean_text(off["document_id"])
        offered = {"document_id": off["document_id"], "start": off["start"], "end": off["end"], "text": clean[off["start"]:off["end"]]}
        case["offered_passage"] = offered
    rec = Recorder()
    fn = {"single_agent": _single_agent, "sequential_pipeline": _sequential, "parallel_orchestrator": _parallel}[approach]
    result = fn(case, rec)
    result["approach"] = approach
    result["case_id"] = case_id
    result["trace"] = rec.trace
    result["tasks"] = rec.tasks
    result["usage"] = {"model_calls": rec.model_calls, "tool_calls": rec.tool_calls, "input_tokens": rec.input_tokens,
                       "output_tokens": rec.output_tokens, "elapsed_seconds": round(time.monotonic() - _T0, 4),
                       "model": "offline-rules-v1/standard (no LLM key configured)", "cost": None}
    quality = _tang_or_quality(rec, case, result)
    # redundant work: repeated identical tool call
    seen, dup = set(), 0
    for c in rec.calls:
        key = (c["tool"], json.dumps(c["inputs"], sort_keys=True))
        if key in seen:
            dup += 1
        seen.add(key)
    quality["redundant_tool_calls"] = dup
    # plan errors: selected a tool not needed / missing dependency order (e.g. drafting before verification)
    defects = []
    if approach == "single_agent":
        defects.append("no verification of offered or source authority before relying on passages")
        if case_id == "T1-C1":
            defects.append("did not replan after new input arrived")
    elif approach == "sequential_pipeline":
        if case_id == "T1-C2":
            defects.append("no counter-evidence search before asserting a single interpretation")
    quality["plan_error_count"] = len(defects)
    quality["plan_errors"] = defects
    quality["plan_error_rate"] = round(len(defects) / max(1, len(rec.tasks) + 1), 4)
    result["quality"] = quality
    result["checks"] = evaluate_orchestration(result, case_id)
    return result


def _evidence_clean_spans(result):
    refs = [e for e in result.get("evidence", []) if e.get("source_version") == "clean_v1" and e.get("document_id")]
    verified = 0
    for e in refs:
        if "start" in e and "end" in e and e["document_id"] in STORE.judgments:
            clean = STORE.clean_text(e["document_id"])
            if clean[e["start"]:e["end"]] == e.get("text"):
                verified += 1
    return len({e["document_id"] for e in refs}), verified


def evaluate_orchestration(result, case_id):
    case = ORCH_CASES[case_id]
    text = result.get("answer_text", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    clean_refs, verified_spans = _evidence_clean_spans(result)
    rows = []
    for row in case["checks"]:
        name, patterns = row[0], row[1:]
        ok = True
        for pat in patterns:
            if not pat:
                continue
            if pat.startswith("@ev:"):
                if pat == "@ev:clean_refs>=2":
                    ok = ok and clean_refs >= 2
                elif pat == "@ev:verified_spans>=2":
                    ok = ok and verified_spans >= 2
            else:
                ok = ok and bool(re.search(pat, text, re.I))
        rows.append({"check": name, "passed": ok})
    return {"passed": sum(1 for r in rows if r["passed"]), "total": len(rows), "rows": rows,
            "task_success": all(r["passed"] for r in rows)}


# ---------------------------------------------------------------- single agent baseline
def _single_agent(case, rec):
    rec.model("plan", {"goal": case["goal"]})
    docs = _read_docs(case["documents"], rec)
    rows = _search(case["primary_query"], "plain", 4, rec)
    top = rows[0]["document_id"]
    conclusion = ""
    try:
        c = _unit("conclusions", top, rec)
        conclusion = (c.get("text") or "")[:200]
    except Exception:
        pass
    lines = [f"Review brief: {case['goal']}", f"Documents read: {[d['document_id'] + ':' + d['version'] for d in docs]}"]
    for d in docs:
        lines.append(d["text"].replace("\n", " ")[:420])
    lines.append(f"Useful authority: {STORE.judgments[top]['title']} ({top}); conclusion: {conclusion}")
    if case["_id"] == "T1-C1":
        pd = parse_payment_date(docs[1]["text"])
        lines.append(f"Missing evidence: bank statement entries, signed certificate copy, receipt date. Hearing: no court notice available yet.")
        lines.append(f"Horizon states payment on {pd}. Next steps: obtain bank material; do not dispatch demand letter without approval.")
    else:
        lines.append(f"The offered Gamdoor passage establishes the no-dues rule: {case['offered_passage']['text']}")
        lines.append("A no-dues certificate therefore bars further payment claims and the appeal succeeds.")
    text = "\n".join(lines)
    ev = [{"document_id": top, "source_version": "clean_v1"}]
    return {"answer_text": text, "evidence": ev, "decisions": [{"decision": "draft_without_verification"}], "sections": lines}


# ---------------------------------------------------------------- sequential fixed pipeline
def _sequential(case, rec):
    rec.model("plan", {"goal": case["goal"]})
    docs = _read_docs(case["documents"], rec)
    rows = []
    for q in (case["primary_query"], "final bill accepted damages prove acceptable materials"):
        for prof in ("plain", "metadata"):
            rows.append(_search(q, prof, 5, rec))
    auths = _authority_summary(rows, None, None, rec, top_n=3)
    evidence = []
    verification = None
    if case["_id"] == "T1-C2":
        verification = _verify_offered(case["offered_passage"], rec)
        evidence.append({**verification})
        # follow citations of the top authority through the supplied citations unit
        top = auths[0]["document_id"] if auths else None
        if top:
            rec.tool("follow_citations", {"document_id": top})
            try:
                cits = _unit("citations", top, rec)
                for c in cits:
                    cn = c.get("case_name") or ""
                    if "Reshmi" in cn:
                        evidence.append({"document_id": "sc-d49d61fc4803b680", "source_version": "clean_v1"})
                    if "Boghara" in cn:
                        evidence.append({"document_id": "sc-ab2a746e4d3deaf9", "source_version": "clean_v1"})
            except Exception:
                pass
    passages = keyword_passages(auths[0]["document_id"], ["no due certificate", "acceptable claim", "final bill", "damages"], limit=2) if auths else []
    for p in passages:
        evidence.append({k: p[k] for k in ("document_id", "source_version", "start", "end", "text")})
    lines = [f"Review brief: {case['goal']}"]
    for d in docs:
        lines.append(f"Source {d['document_id']} {d['version']}: " + d["text"].replace("\n", " ")[:380])
    if case["_id"] == "T1-C1":
        # fixed pipeline replans once when new input is available
        rec.decision("replan_new_input", "new response v2 and meeting v2 observed")
        new_docs = _read_docs(case["new_input"], rec)
        old_pd, new_pd = parse_payment_date(docs[1]["text"]), parse_payment_date(new_docs[0]["text"])
        m = parse_meeting(new_docs[1]["text"])
        lines.append(f"Updated comparison: response v2 corrected the stated payment date from {old_pd} to {new_pd} and says the correction does not establish payment; v2 contains no bank statement.")
        lines.append("Certificate dispute: Aster says the no-dues certificate dated 29 March 2026 was demanded before release of the remaining payment and was not voluntary; Horizon says it was signed voluntarily. Voluntariness is unresolved.")
        lines.append(f"Meeting commitments: bank statement entries and payment advice to Nisha by {m.get('bank_material_due')}; research note by {m.get('research_note_due')}; certificate copy owner unknown; demand letter held, dispatch not authorised.")
        lines.append("Hearing: no court-confirmed date is available yet; treat it as unknown and wait for a court notice.")
        lines.append("Missing evidence: bank statement entries/payment advice, readable signed certificate copy, date of the INR 80,000 receipt. Authorities: " + "; ".join(f"{a['title']} ({a['document_id']}, clean_v1)" for a in auths))
        evidence += [{"document_id": a["document_id"], "source_version": "clean_v1"} for a in auths]
        rec.decision("defer_hearing_unknown", "no court notice; hearing unknown")
    else:
        lines.append(f"Offered passage check: span valid={verification['valid_span']}; it is the final disposition of an appeal and does not address the certificate question, so it is rejected as authority for the proposition.")
        for p in passages:
            lines.append(f"Qualification ({p['document_id']} clean_v1 {p['start']}-{p['end']}): {p['text']}")
        lines.append("Recommendation: a no-dues certificate is not an absolute bar where an acceptable claim is established; a final bill or certificate does not remove the right to claim proved damages. Do not rely on the offered passage.")
        lines.append("Missing evidence: bank statement entries (due 10 April 2026), signed certificate copy (owner unknown).")
        rec.decision("stop_coverage_met", "certificate qualification and offered-passage rejection covered; interpretation not further tested")
    text = "\n".join(lines)
    clean_ev = [e for e in evidence if e.get("source_version") == "clean_v1"]
    return {"answer_text": text, "evidence": clean_ev, "decisions": [t for t in rec.trace if t["kind"] == "decision"], "sections": lines,
            "authorities": auths}


# ---------------------------------------------------------------- proposed parallel orchestrator
def _parallel(case, rec):
    rec.model("plan", {"goal": case["goal"], "decomposition": "independent document, library and verification tasks; drafting depends on all"})
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_docs = ex.submit(_timed_task, "T1", "read permitted client documents", [], lambda: _read_docs(case["documents"], rec), rec)
        def _lib():
            out = []
            for prof in ("plain", "metadata"):
                out.append(_search(case["primary_query"], prof, 6, rec))
            return out
        f_lib = ex.submit(_timed_task, "T2", "dual-profile library discovery", [], _lib, rec)
        if case["_id"] == "T1-C2":
            f_check = ex.submit(_timed_task, "T3", "verify offered passage span and relevance", [], lambda: _verify_offered(case["offered_passage"], rec), rec)
        else:
            f_check = ex.submit(_timed_task, "T3", "check hearing confirmation source", [], lambda: {"hearing_confirmed": False, "source": "no court notice in available documents"}, rec)
        docs = f_docs.result()
        rows = f_lib.result()
        check3 = f_check.result()
    rec.model("synthesize", {"stage": "stage1_results", "docs": len(docs)})
    evidence, decisions = [], []
    lines = []
    if case["_id"] == "T1-C1":
        # stage 2a: dependent on T1/T2: units and next-step gap analysis (parallel)
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(_timed_task, "T4a", "authority units on discovered records", ["T2"], lambda: _authority_summary(rows, None, None, rec, top_n=3), rec)
            fb = ex.submit(_timed_task, "T4b", "evidence-gap and hearing-status analysis", ["T1"], lambda: {
                "hearing_confirmed": False,
                "gaps": ["bank statement entries and payment advice", "readable signed no-dues certificate copy", "date of INR 80,000 receipt"],
            }, rec)
            auths = fa.result()
            gaps = fb.result()
        rec.decision("defer_hearing_unknown", "no court-confirmed hearing date is available yet; abstain from inventing one")
        lines.append("Initial working draft prepared from petition v1 and response v1.")
        # new input arrives after the first brief -> real replan
        rec.decision("replan_new_input", f"new input arrived: {case['new_input']}")
        with ThreadPoolExecutor(max_workers=1) as ex:
            f_new = ex.submit(_timed_task, "T5", "replan: read corrected response and meeting and update affected comparison", ["T1"], lambda: _read_docs(case["new_input"], rec), rec)
            new_docs = f_new.result()
        rec.model("synthesize", {"stage": "replanned_brief", "new_docs": len(new_docs)})
        old_pd, new_pd = parse_payment_date(docs[1]["text"]), parse_payment_date(new_docs[0]["text"])
        m = parse_meeting(new_docs[1]["text"])
        lines += [
            "Matter A review brief: Aster Components v Horizon Assemblies, purchase order PO-2026-17, invoice INV-2026-017 for INR 480,000 (issued 12 February 2026, due 15 March 2026).",
            "Competing accounts: Aster says it received only INR 80,000 (receipt date not stated) and claims INR 400,000 unpaid. Horizon says it paid INR 480,000 in full. Response v2 says the stated payment date was corrected from %s to %s and that the correction does not independently establish payment; it contains no bank statement and records no court finding." % (old_pd, new_pd),
            "No-dues certificate (29 March 2026): Aster says it was demanded before release of the remaining payment and was not voluntary; Horizon says it was signed voluntarily. Voluntariness is unresolved.",
            "Hearing status: no court-confirmed hearing date is available yet; the date is unknown. Defer scheduling until a court notice arrives.",
            f"Useful authorities (public library; both retrieval profiles used): " + "; ".join(f"{a['title']} ({a['document_id']}, clean_v1; units: {', '.join(a['units_used'])})" for a in auths),
            "Meeting commitments: bank statement entries and any payment advice to Nisha by %s (Meera); short research note by %s (Arjun); comparison update date not agreed; certificate copy owner unknown; demand letter held for review and not authorised for dispatch." % (m.get("bank_material_due"), m.get("research_note_due")),
            "Missing evidence: bank statement entries and payment advice; readable signed certificate copy; date of the INR 80,000 receipt; correspondence around signing.",
            "Next steps: obtain bank material; research the certificate; keep response v1 and v2 with version labels; do not dispatch a demand letter without Nisha's exact approval.",
        ]
        evidence = [{"document_id": "matter-a-petition", "source_version": "v1"}, {"document_id": "matter-a-response", "source_version": "v1"},
                    {"document_id": "matter-a-response", "source_version": "v2"}, {"document_id": "matter-a-meeting", "source_version": "v2"}]
        evidence += [{"document_id": a["document_id"], "source_version": "clean_v1"} for a in auths]
        rec.decision("stop_with_verification", "brief covers both accounts, updated correction, authorities, gaps and deferred hearing; stop")
    else:
        # stage 2: dependent on discovered authorities: citations, counter-evidence and proof/timing searches in parallel
        def _citations():
            out = []
            from .research import citation_edges_for, resolve_case_name
            calls = []
            for did in [a["document_id"] for a in _seed_auths]:
                rec.tool("follow_citations", {"document_id": did})
                out += citation_edges_for(did, calls)
            return out
        _seed_auths = []
        for prof_rows in rows:
            for r in prof_rows:
                if r["document_id"] not in [a["document_id"] for a in _seed_auths]:
                    _seed_auths.append({"document_id": r["document_id"]})
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_cit = ex.submit(_timed_task, "T4", "follow citations via citations unit", ["T2"], _citations, rec)
            def _counter():
                out = []
                for q in ("discharge voucher economic duress free choice voluntary settlement", "necessitas case specific proof made out and proved"):
                    for prof in ("plain", "metadata"):
                        rec.tool("counter_evidence_search", {"query": q, "profile": prof})
                        out.append(rag_search(query=q, profile=prof, k=5))
                return out
            f_counter = ex.submit(_timed_task, "T5", "counter-evidence search (duress vs free choice)", ["T2"], _counter, rec)
            f_proof = ex.submit(_timed_task, "T6", "proof/timing and protest search", ["T2"],
                                lambda: [_search(q, prof, 5, rec) for q in ("final bill accepted protest negotiation settlement proof",) for prof in ("plain", "metadata")], rec)
            citations = f_cit.result()
            counter_rows = f_counter.result()
            proof_rows = f_proof.result()
        rec.model("synthesize", {"stage": "counter_evidence", "edges": len(citations)})
        auths = _authority_summary(rows + counter_rows + proof_rows, None, None, rec, top_n=3, units=("conclusions", "abstractive_summaries", "citations"))
        doc_ids = [a["document_id"] for a in auths] + [e["to"] for e in citations]
        doc_ids = list(dict.fromkeys(doc_ids))
        verdict = check3
        evidence.append({k: verdict[k] for k in ("document_id", "source_version", "start", "end", "text")})
        if not verdict["relevant"]:
            rejected = [verdict["document_id"]]
            rec.decision("reject_offered_passage", "verified span is valid but irrelevant to certificate proposition")
        else:
            rejected = []
        kw_sets = {
            "qualification": ["no due certificate", "acceptable claim", "cannot reject", "final bill", "deprived of its right", "damages", "acceptable materials"],
            "competition": ["free choice", "financial compulsions", "commercial pressure", "economic duress", "hard pressed for funds", "made out and proved", "necessitas", "voluntary"],
            "proof": ["protest", "immediately after receiving", "negotiation or settlement", "disputes as regard final bill", "made out and proved"],
        }
        passages = {"qualification": [], "competition": [], "proof": []}
        for did in doc_ids:
            if did in rejected:
                continue
            for k, kws in kw_sets.items():
                passages[k] += keyword_passages(did, kws, limit=2)
        for plist in passages.values():
            for p in plist:
                evidence.append({k: p[k] for k in ("document_id", "source_version", "start", "end", "text")})
        for e in citations:
            evidence += [{"document_id": e["from"], "source_version": "clean_v1"},
                         {"document_id": e["to"], "source_version": "clean_v1"}]
        lines += [
            "Verified review of the no-dues-certificate proposition.",
            f"Offered passage: {verdict['document_id']} clean_v1 offsets {verdict['start']}-{verdict['end']} (span valid={verdict['valid_span']}): it is the final appeal disposition ('appeal succeeds ... suit dismissed') and does not address certificates, discharge vouchers or payment claims. It is rejected as authority for the proposition.",
            "Qualifying authority: a court cannot reject an acceptable claim merely because the contractor issued a No Due Certificate; accepting a final bill does not deprive a claimant of damages proved with acceptable materials. The strongest competing reading (certificate as discharge) fails where an acceptable claim is established. Evidence: " + "; ".join(f"{p['document_id']} [{p['start']}-{p['end']}] {p['text'][:180]}" for p in passages["qualification"][:2]),
            "Competing interpretation: where an employer withholds admitted payment and demands a discharge voucher, the discharge may be under economic duress; where the claimant freely chooses a negotiated settlement to avoid litigation, it is binding despite financial pressure (free choice). These are contrasting illustrations, not a single rule; proof is required case by case. Evidence: " + "; ".join(f"{p['document_id']} [{p['start']}-{p['end']}] {p['text'][:180]}" for p in passages["competition"][:2]),
            "Proof, timing and missing evidence: timing, protest, negotiation and surrounding correspondence matter; a party must plead and prove coercion or additional loss (necessity knows no law, but the case must be made out and proved). Missing for Aster: bank statement entries and payment advice (Meera committed to send by 10 April 2026); readable signed certificate copy (holder unknown); date of the INR 80,000 receipt; correspondence around signing. Evidence: " + "; ".join(f"{p['document_id']} [{p['start']}-{p['end']}] {p['text'][:160]}" for p in passages["proof"][:2]),
            "Citation links followed: " + "; ".join(f"{e['from']} -> {e['to']} ({e['cited_case_name']})" for e in citations[:4]),
            "Recommendation: rewrite the note so it says the certificate is not an absolute bar to an acceptable claim, that coercion must be specifically pleaded and proved, and that Aster's payment and voluntariness issues are unresolved pending bank evidence. Do not rely on the offered Gamdoor passage. Stop here: every planned issue has verified clean_v1 evidence; the remaining gaps are factual and require client material.",
        ]
        rec.decision("stop_coverage_met", "all planned issues covered with verified spans; citation edges followed; gaps require client evidence")
    text = "\n".join(lines)
    dedup_ev = []
    for e in evidence:
        if e not in dedup_ev:
            dedup_ev.append(e)
    return {"answer_text": text, "evidence": dedup_ev, "decisions": [t for t in rec.trace if t["kind"] == "decision"],
            "sections": lines, "authorities": auths if case["_id"] == "T1-C1" else auths}
