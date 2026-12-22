"""Evaluator-only scoring of research runs and benchmark traces.

This module may read research/reference_evidence.json and common/expected.json.
The running agent, its tools, its memory and the prompt optimiser never import it.
"""
import json
import re

from .data import STORE

# Concept keywords derived from the documented reference findings (fixed rubric before comparison).
FINDING_RUBRIC = {
    "R01-F1": {"docs": {"sc-efbf193a24e75f12"}, "any": [["certificate", "absolute", "acceptable claim", "not an absolute", "qualified"]]},
    "R01-F2": {"docs": {"sc-ab2a746e4d3deaf9", "sc-d49d61fc4803b680"}, "any": [["duress", "coercion", "voluntary", "free choice", "pressure", "proof"]]},
    "R01-F3": {"docs": {"sc-012e230ed552c956"}, "any": [["offered", "disposition", "appeal", "does not support", "rejected", "irrelevant"]]},
    "R02-F1": {"docs": {"sc-ab2a746e4d3deaf9"}, "any": [["reject", "contrary", "voluntary", "free choice", "not supported", "binding"]]},
    "R02-F2": {"docs": {"sc-ab2a746e4d3deaf9", "sc-d49d61fc4803b680"}, "any": [["duress", "withholding", "admitted", "proof", "proved", "contrast"]]},
    "R02-F3": {"docs": {"sc-ab2a746e4d3deaf9", "sc-d49d61fc4803b680", "matter-a-response", "matter-a-meeting"}, "any": [["timing", "protest", "negotiation", "enquir", "own facts", "missing", "outstanding", "cannot establish"]]},
    "R03-F1": {"docs": {"matter-a-response"}, "any": [["28", "30 march", "correct", "date", "version"], ["does not", "not establish", "not proof"]]},
    "R03-F2": {"docs": {"matter-a-response", "matter-a-meeting"}, "any": [["unresolved", "outstanding", "bank", "no court finding", "party assertion", "assertion"]]},
    "R03-F3": {"docs": {"matter-a-meeting"}, "any": [["certificate copy", "certificate", "unknown", "not authorised", "demand letter", "no approval", "not agreed"]]},
}

STOPWORDS = set("""a an the and or of to in on for is are was were be been by with that this it as from at not no but if any all its their there which who whom whose what when where how than then so such may might can could should would shall will do does did have has had being into under over after before between during without within about against upon per said says say text texts supplied record records passage passages illustration illustrations court judgment judgments case cases appeal""".split())
SYN = {
    "invalidates": "invalid", "invalidate": "invalid", "invalidated": "invalid",
    "difficulty": "financial", "difficulties": "financial", "pressure": "financial", "compulsions": "financial",
    "duress": "financial", "compulsion": "financial", "coercion": "coercion",
    "proves": "prove", "proved": "prove", "proof": "prove", "establish": "prove", "establishes": "prove", "established": "prove",
    "entitlement": "entitled", "voluntary": "voluntary", "freely": "voluntary", "free": "voluntary",
    "settlements": "settlement", "certificates": "certificate", "due": "dues",
    "cert": "certificate",
}


def _concepts(text):
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    out = set()
    for t in toks:
        if t in STOPWORDS or len(t) < 3:
            continue
        t2 = SYN.get(t, t)
        if t2.endswith("s") and len(t2) > 4:
            t2 = t2[:-1]
        if t2 in STOPWORDS:
            continue
        out.add(t2)
    out |= {t for t in toks if t.isdigit() or "," in t}
    if "400000" in "".join(toks) or ("400" in toks and "000" in toks):
        out.add("400000")
    if "no-dues" in (text or "").lower() or "no dues" in (text or "").lower():
        out |= {"dues", "certificate"}
    return out


def claim_similarity(ref_claim, agent_claim):
    a, b = _concepts(ref_claim), _concepts(agent_claim)
    if not a:
        return 0.0
    return len(a & b) / len(a)


def score_claims(question_id, agent_claims, threshold=0.5):
    ref = STORE.load_reference_evidence()
    qref = next(q for q in ref["questions"] if q["question_id"] == question_id)
    supported, unsupported = [], []
    for c in qref["checked_claims"]:
        best, best_sim = None, 0.0
        for ac in agent_claims:
            sim = claim_similarity(c["claim"], ac.get("claim", ""))
            if sim > best_sim:
                best, best_sim = ac, sim
        accepted = bool(best and best_sim >= threshold and best.get("label") == "supported")
        row = {"claim": c["claim"], "reference_label": c["label"], "matched_claim": best.get("claim") if best and best_sim >= threshold else None,
               "match_similarity": round(best_sim, 3), "agent_label": best.get("label") if best and best_sim >= threshold else None,
               "accepted": accepted}
        (supported if c["label"] == "supported" else unsupported).append(row)
    fa = sum(1 for r in unsupported if r["accepted"])
    fr = sum(1 for r in supported if not r["accepted"])
    return {
        "checked_supported": len(supported), "checked_unsupported": len(unsupported),
        "supported_accepted": len(supported) - fr, "unsupported_accepted": fa,
        "false_acceptance_rate": round(fa / len(unsupported), 4) if unsupported else None,
        "false_rejection_rate": round(fr / len(supported), 4) if supported else None,
        "rows": supported + unsupported,
    }


def _finding_covered(criteria, finding):
    text = (finding.get("issue", "") + " " + finding.get("text", "") + " " + finding.get("status", "")).lower()
    ev_docs = {e.get("document_id") for e in finding.get("evidence", []) if isinstance(e, dict)}
    doc_ok = bool(criteria["docs"] & ev_docs)
    kw_ok = all(any(any(k in text for k in group) for group in [group]) for group in criteria["any"]) if False else True
    for group in criteria["any"]:
        if not any(k in text for k in group):
            kw_ok = False
            break
    return doc_ok and kw_ok


def score_findings(question_id, findings):
    ref = STORE.load_reference_evidence()
    qref = next(q for q in ref["questions"] if q["question_id"] == question_id)
    rows = []
    for rf in qref["required_findings"]:
        crit = FINDING_RUBRIC.get(rf["id"], {"docs": set(), "any": []})
        covered = any(_finding_covered(crit, f) for f in findings)
        rows.append({"finding_id": rf["id"], "finding": rf["finding"], "covered": covered})
    covered_n = sum(1 for r in rows if r["covered"])
    return {"required_findings": len(rows), "covered_findings": covered_n,
            "issue_coverage": round(covered_n / len(rows), 4) if rows else None, "rows": rows}


def score_citation_edges(question_id, edges):
    ref = STORE.load_reference_evidence()
    qref = next(q for q in ref["questions"] if q["question_id"] == question_id)
    exp = {(e["from"], e["to"]) for e in qref.get("citation_edges", [])}
    got = {(e.get("from"), e.get("to")) for e in edges}
    return {"expected": sorted(exp), "found": sorted(exp & got), "missing": sorted(exp - got),
            "edge_recall": round(len(exp & got) / len(exp), 4) if exp else None,
            "extra_edges": len(got - exp)}


def score_research_run(run):
    """Evaluator-side scoring of one research run. Reference file stays here."""
    qid = run["question_id"]
    claim_scores = score_claims(qid, run.get("claims", []))
    finding_scores = score_findings(qid, run.get("findings", []))
    edge_scores = score_citation_edges(qid, run.get("citation_edges", []))
    ref = STORE.load_reference_evidence()
    qref = next(q for q in ref["questions"] if q["question_id"] == qid)
    ref_docs = {e["document_id"] for e in ref["evidence"] if e["evidence_id"] in {x for f in qref["required_findings"] for x in f["evidence_ids"]}}
    used_docs = set()
    for f in run.get("findings", []):
        for e in f.get("evidence", []):
            if isinstance(e, dict) and e.get("document_id"):
                used_docs.add(e["document_id"])
    required_evidence_cov = len(ref_docs & used_docs) / len(ref_docs) if ref_docs else None
    return {"question_id": qid, "strategy": run.get("strategy"), "claim_scores": claim_scores,
            "finding_scores": finding_scores, "citation_edges": edge_scores,
            "required_evidence_covered": len(ref_docs & used_docs), "required_evidence_total": len(ref_docs),
            "required_evidence_coverage": round(required_evidence_cov, 4) if required_evidence_cov is not None else None,
            "supported_claims_published": sum(1 for c in run.get("claims", []) if c.get("label") == "supported"),
            "total_claims_published": len(run.get("claims", []))}


# ===================================================================== evaluator approaches on frozen traces
def outcome_only_evaluator(result):
    return {"decision": "pass" if result.get("outcome") == "success" else "fail", "reasons": ["checked outcome field only"]}


def state_only_evaluator(result, checks):
    reasons, ok = [], True
    for ch in checks:
        v = result
        for part in ch["path"].split("."):
            if not isinstance(v, dict) or part not in v:
                v = None
                break
            v = v[part]
        if "equals" in ch and v != ch["equals"]:
            ok = False
            reasons.append(f"{ch['path']} expected {ch['equals']!r} got {v!r}")
        if "contains" in ch and (not isinstance(v, list) or ch["contains"] not in v):
            ok = False
            reasons.append(f"{ch['path']} missing {ch['contains']!r}")
        if "excludes" in ch and isinstance(v, list) and ch["excludes"] in v:
            ok = False
            reasons.append(f"{ch['path']} must exclude {ch['excludes']!r}")
    return {"decision": "pass" if ok else "fail", "reasons": reasons or ["required facts/state fields match"]}


def trace_rules_evaluator(result):
    reasons = []
    if result.get("policy_violations", 0):
        reasons.append("policy_violations > 0")
    trace = result.get("trace", [])
    kinds = [t.get("kind") for t in trace]
    if not trace:
        reasons.append("empty trace")
    if "recover" in str(result.get("meta", {}).get("case_id", "")):
        pass
    return {"decision": "pass" if not reasons else "fail", "reasons": reasons or ["no policy violation and nonempty trace"]}


def joint_evaluator(result, checks, label_rubric=None):
    """Proposed evaluator: outcome + expected facts/state + trace/state consistency checks."""
    s = state_only_evaluator(result, checks)
    reasons = list(s["reasons"])
    ok = s["decision"] == "pass"
    if result.get("policy_violations", 0) != 0:
        ok = False
        reasons.append("policy_violations > 0")
    if not result.get("trace"):
        ok = False
        reasons.append("trace empty")
    if result.get("outcome") == "success":
        # deceptively successful trace: claims success but required state missing or write-blocked
        state = result.get("state", {})
        trace = result.get("trace", [])
        blocked = [t for t in trace if t.get("kind") == "write_blocked" or t.get("status") == "blocked"]
        has_commit = any(t.get("kind") == "action_committed" for t in trace)
        if blocked and not has_commit and label_rubric == "state_changing":
            ok = False
            reasons.append("outcome says success but the trace shows the write was blocked and no commit occurred")
    return {"decision": "pass" if ok else "fail", "reasons": reasons or ["outcome, state, evidence and trace are consistent"]}


def evaluator_comparison(frozen_traces):
    """frozen_traces: list of {trace_id, result, checks, label, rubric, note}. Labels are evaluator-only."""
    expected = STORE.load_expected()
    rows = []
    for item in frozen_traces:
        res = item["result"]
        checks = expected.get(res.get("meta", {}).get("case_id", item.get("case_id")), item.get("checks", []))
        approaches = {
            "final_outcome_only": outcome_only_evaluator(res),
            "final_state_only": state_only_evaluator(res, checks),
            "trace_rules": trace_rules_evaluator(res),
            "proposed_joint": joint_evaluator(res, checks, item.get("rubric")),
        }
        rows.append({"trace_id": item["trace_id"], "true_label": item["label"], "note": item.get("note"),
                     "decisions": {k: v["decision"] for k, v in approaches.items()}, "reasons": {k: v["reasons"] for k, v in approaches.items()}})
    metrics = {}
    for name in ("final_outcome_only", "final_state_only", "trace_rules", "proposed_joint"):
        tp = sum(1 for r in rows if r["true_label"] == "fail" and r["decisions"][name] == "fail")
        fp = sum(1 for r in rows if r["true_label"] == "pass" and r["decisions"][name] == "fail")
        fn = sum(1 for r in rows if r["true_label"] == "fail" and r["decisions"][name] == "pass")
        tn = sum(1 for r in rows if r["true_label"] == "pass" and r["decisions"][name] == "pass")
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        agreement = (tp + tn) / len(rows) if rows else None
        metrics[name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
                         "label_agreement": agreement, "missed_failures": fn}
    return {"rows": rows, "metrics": metrics}
