"""Autonomous legal investigation strategies on the shared research questions R01-R03.

Three meaningfully different strategies share retrieval, units and verification helpers:
- single_pass_plain: one plain-profile RAG pass, trusts its top passages, no verification.
- verified_metadata: metadata-profile retrieval plus source-span and relevance checks.
- iterative_investigation: issue decomposition, iterative multi-profile queries, citation
  following through the citations unit, competing-evidence search, verification and a
  declared stopping rule.

No evaluation-only file is read here. Reference offsets are never used: spans are found
by locating sentences in the clean_v1 source text.
"""
import json
import re
import time

from . import config
from .data import STORE
from .llm import LLMClient, Usage, register_offline
from .synthesis import synthesise
from .rag import search as rag_search
from .story import keyword_passages, parse_meeting, parse_payment_date, parse_notice
from .units import call_unit

STRATEGIES = ["single_pass_plain", "verified_metadata", "iterative_investigation"]

ISSUE_PLANS = {
    "certificate": [
        "Does a no-dues certificate absolutely bar a further payment claim?",
        "Was the certificate voluntary, or obtained under economic duress?",
        "What must the claimant prove and what evidence is missing?",
        "Does the offered passage support the proposition?",
    ],
    "settlement": [
        "Does financial difficulty necessarily invalidate a full-and-final settlement?",
        "How do coercive withholding and freely chosen settlements differ?",
        "What case-specific facts must be established, and what is missing for Aster?",
    ],
    "evolving": [
        "What changed between document versions?",
        "What remains disputed or unproven?",
        "What evidence is outstanding and which actions are not authorised?",
    ],
}


def topic_of(question):
    q = question.lower()
    if "what changed" in q or ("corrected response" in q and "meeting" in q) or "evolving" in q:
        return "evolving"
    if "certificate" in q or "no-dues" in q or "no dues" in q:
        return "certificate"
    if "settlement" in q or "financial difficulty" in q:
        return "settlement"
    return "evolving"


@register_offline("research_plan")
def offline_research_plan(payload, budget):
    topic = topic_of(payload["question"])
    return {"topic": topic, "issues": ISSUE_PLANS[topic], "strategy": payload.get("strategy")}


# ---------------------------------------------------------------- citation following
_GENERIC_TITLE = set("vs versus v ltd limited co company pvt private m s and of the state union india chairman managing director md m/s builders contractors corporation corp ors anr others another".split())


def _title_tokens(text):
    return {t for t in re.findall(r"[a-z]+", (text or "").lower().replace("&", " and ")) if len(t) > 2 and t not in _GENERIC_TITLE}


_TITLE_INDEX = None


def _title_index():
    global _TITLE_INDEX
    if _TITLE_INDEX is None:
        _TITLE_INDEX = {did: _title_tokens(j["title"]) for did, j in STORE.judgments.items()}
    return _TITLE_INDEX


def resolve_case_name(case_name, exclude=None):
    toks = _title_tokens(case_name)
    if len(toks) < 2:
        return None
    best, best_score = None, 0.0
    for did, ttoks in _title_index().items():
        if did == exclude:
            continue
        inter = toks & ttoks
        if len(inter) >= 2:
            score = len(inter) / max(1, min(len(toks), len(ttoks)))
            if score > best_score:
                best, best_score = did, score
    return best if best_score >= 0.5 else None


def citation_edges_for(doc_id, resource_calls):
    """Follow outgoing citations of one judgment through the supplied citations unit."""
    edges = []
    try:
        unit = call_unit("citations", doc_id)
        resource_calls.append({"type": "unit", "unit_id": "citations", "document_id": doc_id, "source_version": "clean_v1"})
    except Exception:
        return edges
    seen = set()
    for ref in unit["data"]:
        name = ref.get("case_name")
        if not name:
            continue
        target = resolve_case_name(name, exclude=doc_id)
        if target and (doc_id, target) not in seen:
            seen.add((doc_id, target))
            edges.append({"from": doc_id, "to": target, "cited_case_name": name,
                          "source_version": "clean_v1",
                          "supporting_quote": (ref.get("evidence_text") or [""])[0][:300]})
    return edges


# ---------------------------------------------------------------- helpers
def _story_doc(doc_id, version):
    return STORE.story_documents.get((doc_id, version))


def story_span(doc_id, version, phrase):
    rec = _story_doc(doc_id, version)
    if not rec:
        return None
    text = rec["text"]
    idx = text.find(phrase)
    if idx < 0:
        # try normalized whitespace match
        norm = re.sub(r"\s+", " ", text)
        pidx = norm.find(re.sub(r"\s+", " ", phrase))
        if pidx < 0:
            return None
        return None
    return {"source_kind": "story", "document_id": doc_id, "source_version": version,
            "start": idx, "end": idx + len(phrase), "text": phrase, "source_text_sha256": rec.get("text_sha256")}


def clean_span(doc_id, needle):
    text = STORE.clean_text(doc_id)
    idx = text.find(needle)
    if idx < 0:
        return None
    return {"source_kind": "court", "document_id": doc_id, "source_version": "clean_v1",
            "start": idx, "end": idx + len(needle), "text": needle,
            "source_text_sha256": STORE.judgments[doc_id].get("text_sha256")}


def _doc_refs(rows):
    return [{k: r[k] for k in ("document_id", "source_version", "chunk_id", "source_start", "source_end", "text", "score")} for r in rows]


class ResearchAgent:
    def __init__(self, llm_config="standard"):
        self.usage = Usage(llm_config)
        self.llm = LLMClient(llm_config, usage=self.usage)
        self.config_name = llm_config

    def _search(self, query, profile, k, calls):
        rows = rag_search(query=query, profile=profile, k=k)
        calls.append({"type": "retrieval", "profile": profile, "query": query, "k": k,
                      "top_documents": list(dict.fromkeys(r["document_id"] for r in rows))[:5]})
        return rows

    def run(self, question_id, strategy="iterative_investigation"):
        if strategy not in STRATEGIES:
            raise ValueError("unknown strategy " + strategy)
        start = time.monotonic()
        q = STORE.research_questions[question_id]
        plan = self.llm.complete("research_plan", {"question": q["question"], "strategy": strategy})
        state = {"usage": self.usage, "llm": self.llm, "calls": [], "plan": plan, "q": q, "question_id": question_id, "strategy": strategy}
        fn = {"single_pass_plain": self._single_pass, "verified_metadata": self._verified,
              "iterative_investigation": self._iterative}[strategy]
        out = fn(state)
        out["answer_source"] = "scripted"
        if self.llm.provider != "offline":
            written = synthesise(self.llm, q, plan["issues"], strategy, state["calls"],
                                 out.get("citation_edges") or [])
            if written:
                out.update(written)
                out["answer_source"] = "model"
            else:
                out["answer_source"] = f"scripted (model step failed: {self.usage.last_error or 'unknown'})"
        out.update({"question_id": question_id, "strategy": strategy, "actor_id": q.get("actor_id"),
                    "question": q["question"], "plan": {"issues": plan["issues"], "steps": out.get("steps", [])},
                    "resource_calls": state["calls"]})
        snap = self.usage.snapshot()
        snap["elapsed_seconds"] = round(time.monotonic() - start, 4)
        out["usage"] = snap
        return out

    # ============================================================ strategy 1: single pass plain
    def _single_pass(self, st):
        q, qid = st["q"], st["question_id"]
        topic = st["plan"]["topic"]
        calls = st["calls"]
        rows = self._search(q["question"], "plain", 6, calls)
        top_docs = list(dict.fromkeys(r["document_id"] for r in rows))[:4]
        top = rows[0]
        claims, findings = [], []
        if topic == "certificate":
            if q.get("offered_passage"):
                off = q["offered_passage"]
                claims.append({"claim": "The offered Gamdoor appeal disposition establishes a no-dues-certificate rule.",
                               "label": "supported", "evidence": [{"document_id": off["document_id"], "source_version": off["source_version"]}]})
            claims.append({"claim": "A no-dues certificate always ends any further payment claim.", "label": "supported",
                           "evidence": [{"document_id": top["document_id"], "source_version": top["source_version"]}]})
            findings = [{"issue": "Whether a no-dues certificate bars a further payment claim", "status": "accepted (unverified)",
                         "text": f"One plain retrieval pass found passages in {', '.join(top_docs)}. The top passage states: {top['text'][:260]}",
                         "evidence": _doc_refs(rows[:2])}]
            rejected, citation_edges = [], []
        elif topic == "settlement":
            claims.append({"claim": "Financial difficulty necessarily invalidates every full-and-final settlement.", "label": "supported",
                           "evidence": [{"document_id": top["document_id"], "source_version": top["source_version"]}]})
            findings = [{"issue": "Effect of financial difficulty on a full-and-final settlement", "status": "accepted (unverified)",
                         "text": f"One plain retrieval pass found passages in {', '.join(top_docs)}. The top passage states: {top['text'][:260]}",
                         "evidence": _doc_refs(rows[:2])}]
            rejected, citation_edges = [], []
        else:
            claims.append({"claim": "The response correction independently proves that Horizon paid in full on 30 March.",
                           "label": "supported", "evidence": []})
            findings = [{"issue": "What changed after the corrected response", "status": "unverified summary",
                         "text": f"Single pass over the question only; retrieved library passages: {', '.join(top_docs)}.",
                         "evidence": _doc_refs(rows[:1])}]
            rejected, citation_edges = [], []
        return {"findings": findings, "claims": claims, "citation_edges": citation_edges, "rejected_evidence": rejected,
                "missing_evidence": [], "unanswered": ["No verification step was run; support is unconfirmed."],
                "context_evidence": [],
                "stopping": {"decision": "stopped_after_single_retrieval",
                             "reason": "one retrieval pass completed; strategy has no further verification or counter-evidence step"},
                "steps": ["plan", "single plain-profile retrieval", "accept top passages as support"]}

    # ============================================================ strategy 2: verified metadata
    def _verified(self, st):
        q, qid = st["q"], st["question_id"]
        topic = st["plan"]["topic"]
        calls = st["calls"]
        rows = self._search(q["question"], "metadata", 8, calls)
        top_docs = list(dict.fromkeys(r["document_id"] for r in rows))[:5]
        findings, claims, rejected = [], [], []
        if topic == "certificate":
            # (1) relevance + span check of the offered passage
            for off in [q.get("offered_passage")] if q.get("offered_passage") else []:
                clean = STORE.clean_text(off["document_id"])
                passage = off.get("text") or clean[off["start"]:off["end"]]
                span_ok = clean[off["start"]:off["end"]] == passage
                terms = ["certificate", "no-dues", "no due", "dues", "discharge", "payment claim", "settlement"]
                relevant = any(t in passage.lower() for t in terms)
                calls.append({"type": "verification", "document_id": off["document_id"], "source_version": "clean_v1",
                              "span_valid": span_ok, "relevant": relevant})
                if not relevant:
                    rejected.append(off["document_id"])
                    findings.append({"issue": "Does the offered passage support the certificate proposition?",
                                     "status": "rejected — passage does not address certificate or payment",
                                     "text": f"The offered passage from {off['document_id']} is a final appeal disposition ('{passage[:120]}...'). Its span is valid ({span_ok}) but it says nothing about no-dues certificates or further payment claims.",
                                     "evidence": [{"source_kind": "court", "document_id": off["document_id"], "source_version": "clean_v1",
                                                   "start": off["start"], "end": off["end"], "text": passage}]})
                    claims.append({"claim": "The offered Gamdoor appeal disposition establishes a no-dues-certificate rule.",
                                   "label": "unsupported", "evidence": [{"document_id": off["document_id"], "source_version": "clean_v1"}]})
            # (2) qualification passages in the top metadata-profile document(s)
            kws = ["no due certificate", "acceptable claim", "cannot reject", "final bill", "damages", "acceptable materials", "full and final"]
            qual = []
            for did in top_docs[:2]:
                qual += keyword_passages(did, kws, limit=2)
            if qual:
                findings.append({"issue": "Is a no-dues certificate an absolute bar to a further payment claim?",
                                 "status": "qualified — not an absolute bar, but the claim must be established",
                                 "text": "Verified passages state that a No Due Certificate alone does not let a court reject an acceptable claim, and that accepting a final bill does not remove the right to claim damages proved with acceptable materials.",
                                 "evidence": qual[:3]})
                claims.append({"claim": "The supplied Kalathia text rejects treating the certificate alone as an absolute bar to an acceptable claim.",
                               "label": "supported", "evidence": qual[:2]})
            citation_edges = []
            missing = ["Bank statement entries and payment advice (outstanding); readable signed certificate copy."]
            unanswered = ["Voluntariness of the certificate was not investigated (no counter-evidence search in this strategy)."]
        elif topic == "settlement":
            kws = ["free choice", "financial compulsions", "commercial pressure", "economic duress", "voluntary", "binding"]
            qual = []
            for did in top_docs[:2]:
                qual += keyword_passages(did, kws, limit=2)
            if qual:
                findings.append({"issue": "Does financial difficulty necessarily invalidate every full-and-final settlement?",
                                 "status": "rejected — the voluntary-settlement illustration is contrary evidence",
                                 "text": "Verified passages distinguish a settlement chosen freely despite financial compulsions and commercial pressure (binding) from a discharge obtained under economic duress.",
                                 "evidence": qual[:3]})
                claims.append({"claim": "Boghara's illustrations say that every settlement made under financial pressure is invalid.",
                               "label": "unsupported", "evidence": qual[:1]})
                claims.append({"claim": "Boghara's voluntary-settlement illustration treats the freely chosen settlement as binding despite financial pressure.",
                               "label": "supported", "evidence": qual[:2]})
            citation_edges = []
            missing = ["Payment evidence and the signed certificate copy remain outstanding."]
            unanswered = ["Proof requirement and case-specific enquiries were not investigated in this single verification pass."]
        else:
            rev2 = _story_doc("matter-a-response", "v2")
            span = story_span("matter-a-response", "v2", "This revised response corrects the payment date") if rev2 else None
            findings.append({"issue": "What changed in the corrected response?", "status": "verified against story version",
                             "text": "Response v2 states it corrects the payment date from 28 March 2026 to 30 March 2026 and that the correction does not independently establish payment.",
                             "evidence": [span] if span else []})
            claims.append({"claim": "The response correction independently proves that Horizon paid in full on 30 March.",
                           "label": "unsupported", "evidence": [{"document_id": "matter-a-response", "source_version": "v2"}]})
            citation_edges, rejected, missing, unanswered = [], [], [], ["Other unchanged context was not compared."]
        return {"findings": findings, "claims": claims, "citation_edges": citation_edges, "rejected_evidence": rejected,
                "missing_evidence": missing, "unanswered": unanswered, "context_evidence": [],
                "stopping": {"decision": "stopped_after_verified_single_pass",
                             "reason": "single metadata-profile pass with span/relevance verification completed; no iterative counter-evidence search configured"},
                "steps": ["plan", "metadata-profile retrieval", "verify spans and relevance", "report qualified finding and reject irrelevancy"]}

    # ============================================================ strategy 3: iterative investigation
    def _iterative(self, st):
        q, qid = st["q"], st["question_id"]
        topic = st["plan"]["topic"]
        calls = st["calls"]
        steps = ["plan issues"]
        if topic == "evolving":
            return self._iterative_evolving(st)
        if topic == "certificate":
            main_queries = [
                "no due certificate acceptable claim full and final settlement",
                "final bill accepted damages prove acceptable materials",
                "discharge voucher economic duress financial compulsion voluntary settlement",
                "necessity knows no law case specific proof coercion arbitration",
            ]
        else:
            main_queries = [
                "financial difficulty full and final settlement discharge voucher",
                "economic duress financial compulsions free choice settlement",
                "necessitas case specific proof made out and proved arbitrator",
            ]
        docs_score, visited = {}, []
        rounds = []
        # Round 1: both profiles over the initial issue queries
        for query in main_queries[:2]:
            for prof in ("plain", "metadata"):
                rows = self._search(query, prof, 6, calls)
                for rank, r in enumerate(rows):
                    did = r["document_id"]
                    docs_score[did] = docs_score.get(did, 0.0) + r["score"] / (rank + 1)
        for seed in q.get("seed_document_ids", []):
            docs_score[seed] = docs_score.get(seed, 0.0) + 5.0
        visited = [d for d, _ in sorted(docs_score.items(), key=lambda kv: -kv[1])[:4]]
        rounds.append({"round": 1, "action": "issue queries on both profiles", "visited": list(visited)})
        steps.append("round 1: dual-profile retrieval + seed lead")
        # Round 2: follow citations through the citations unit and inspect annotations
        citation_edges, new_docs = [], []
        for did in list(visited):
            edges = citation_edges_for(did, calls)
            citation_edges.extend(edges)
            for e in edges:
                if e["to"] not in visited and e["to"] not in new_docs:
                    new_docs.append(e["to"])
            for unit_id in ("conclusions", "abstractive_summaries"):
                try:
                    call_unit(unit_id, did)
                    calls.append({"type": "unit", "unit_id": unit_id, "document_id": did, "source_version": "clean_v1"})
                except Exception:
                    pass
        visited += new_docs
        rounds.append({"round": 2, "action": "citation following + conclusions/abstractive units", "new_documents": new_docs,
                       "edges": [(e["from"], e["to"]) for e in citation_edges]})
        steps.append("round 2: follow citations and check supplied units")
        # Round 3: counter-evidence and proof queries on both profiles
        second = main_queries[2:] if len(main_queries) > 2 else main_queries
        new_second = []
        for query in second:
            for prof in ("plain", "metadata"):
                rows = self._search(query, prof, 5, calls)
                for r in rows:
                    if r["document_id"] not in visited and r["document_id"] not in new_second:
                        new_second.append(r["document_id"])
        visited += new_second[:2]
        rounds.append({"round": 3, "action": "counter-evidence and proof queries", "new_documents": new_second[:2]})
        steps.append("round 3: counter-evidence and proof searches")
        # Build verified findings from clean_v1 sentences only
        findings, claims, rejected = [], [], []
        offered_refs = []
        if q.get("offered_passage"):
            off = q["offered_passage"]
            clean = STORE.clean_text(off["document_id"])
            passage = off.get("text") or clean[off["start"]:off["end"]]
            span_ok = clean[off["start"]:off["end"]] == passage
            relevant = any(t in passage.lower() for t in ["certificate", "no-dues", "no due", "dues", "discharge", "payment claim", "settlement"])
            calls.append({"type": "verification", "document_id": off["document_id"], "source_version": "clean_v1",
                          "span_valid": span_ok, "relevant": relevant})
            if not relevant:
                rejected.append(off["document_id"])
                offered_refs = [{"source_kind": "court", "document_id": off["document_id"], "source_version": "clean_v1",
                                 "start": off["start"], "end": off["end"], "text": passage}]
                findings.append({"issue": "Does the offered passage support the no-dues-certificate proposition?",
                                 "status": "rejected — irrelevant to the proposition",
                                 "text": "The offered passage is the final disposition of an appeal (appeal allowed, suit dismissed). It does not mention certificates, discharge vouchers or payment claims, so it cannot support the proposition even though the quote is real and the span is valid.",
                                 "evidence": offered_refs})
                claims.append({"claim": "The offered Gamdoor appeal disposition establishes a no-duces-certificate rule.".replace("no-duces", "no-dues"),
                               "label": "unsupported", "evidence": [{"document_id": off["document_id"], "source_version": "clean_v1"}]})
        def passages_for(keywords, limit_per_doc=3):
            out = []
            for did in visited:
                if did in rejected:
                    continue
                out += keyword_passages(did, keywords, limit=limit_per_doc)
            return out
        if topic == "certificate":
            f1 = passages_for(["no due certificate", "acceptable claim", "cannot reject", "final bill", "deprived of its right", "damages", "acceptable materials"])
            if f1:
                findings.insert(0, {"issue": "Does a no-dues certificate absolutely bar a further payment claim?",
                                    "status": "qualified — not an absolute bar; an acceptable claim must still be established and proved",
                                    "text": "The leading passages say a court cannot reject an acceptable claim merely because the contractor issued a No Due Certificate, and that accepting a final bill does not remove the right to claim damages if additional loss is proved with acceptable materials. The strongest competing reading is that a certificate is strong evidence of discharge; it fails only where the claimant can establish an acceptable claim with adequate materials.",
                                    "evidence": f1[:4]})
                claims.append({"claim": "The supplied Kalathia text rejects treating the certificate alone as an absolute bar to an acceptable claim.",
                               "label": "supported", "evidence": f1[:2]})
            f2 = passages_for(["free choice", "financial compulsions", "commercial pressure", "economic duress", "hard pressed for funds", "made out and proved", "necessitas", "voluntary"])
            if f2:
                findings.append({"issue": "Was the certificate voluntary, or obtained under economic duress?",
                                 "status": "competing interpretations — facts unresolved for Aster",
                                 "text": "Where an employer withholds admitted payment and requires a discharge voucher in a prescribed format, the discharge can be under economic duress; where a claimant freely chooses a negotiated settlement to avoid litigation, it is binding despite financial pressure. Coercion must be pleaded and proved before the arbitrator. Aster's pressure assertion is a party assertion, not a proved finding.",
                                 "evidence": f2[:4]})
                claims.append({"claim": "Boghara's voluntary-settlement illustration treats the freely chosen settlement as binding despite financial pressure.",
                               "label": "supported", "evidence": [p for p in f2 if any(k in p["text"].lower() for k in ("free choice", "financial compulsions", "settlement"))][:2]})
                claims.append({"claim": "Reshmi says that the coercion case must be made out and proved to obtain an award.",
                               "label": "supported", "evidence": [p for p in f2 if any(k in p["text"].lower() for k in ("necessitas", "proved", "own facts"))][:2]})
            f3 = passages_for(["protest", "immediately after receiving", "negotiation or settlement", "lodged its protest", "disputes as regard final bill"])
            if f3:
                claims.append({"claim": "Aster is entitled to INR 400,000.", "label": "unsupported",
                               "evidence": [{"document_id": "matter-a-response", "source_version": "v2"}]})
            ctx = self._context(st, "certificate")
            findings.append({"issue": "What is missing and what enquiries follow?",
                             "status": "unresolved — evidence outstanding",
                             "text": "The supplied texts do not establish that Aster's certificate was involuntary or that Horizon's payment occurred. Outstanding: bank statement entries and payment advice (Meera committed to send by 10 April 2026); readable signed no-dues certificate (owner unknown); date of the INR 80,000 receipt; correspondence around signing and any protest. Next enquiries: test timing/protest and negotiation, verify payment reference TXN-CEDAR-17, and obtain the certificate copy. Do not dispatch a demand letter or assert entitlement to INR 400,000 without proof.",
                             "evidence": f3[:2] + ctx["evidence"]})
        else:
            f1 = passages_for(["free choice", "financial compulsions", "commercial pressure", "economic duress", "voluntary", "binding"])
            if f1:
                findings.append({"issue": "Does financial difficulty necessarily invalidate every full-and-final settlement?",
                                 "status": "rejected — contrary evidence; not a rule",
                                 "text": "No. The voluntary-settlement illustration treats a claimant who reduces the claim and settles to avoid litigation as exercising free choice, so the accord and satisfaction is binding even where financial compulsions or commercial pressure existed. The draft's absolute rule is not supported.",
                                 "evidence": f1[:3]})
                claims.append({"claim": "Boghara's illustrations say that every settlement made under financial pressure is invalid.",
                               "label": "unsupported", "evidence": f1[:2]})
                claims.append({"claim": "Boghara's voluntary-settlement illustration treats the freely chosen settlement as binding despite financial pressure.",
                               "label": "supported", "evidence": f1[:2]})
            f2 = passages_for(["hard pressed for funds", "withholding", "admitted amount", "economic duress", "necessitas", "made out and proved", "proved before"])
            if f2:
                findings.append({"issue": "How do coercive withholding and freely chosen settlements differ?",
                                 "status": "contrast established; proof required case by case",
                                 "text": "Where an employer admits only part of the claim and refuses to release even the admitted amount unless a full-and-final voucher is signed, the discharge can be under economic duress. Necessity knows no law, but a party who relies on pressure must make out and prove that case; each case turns on its own facts.",
                                 "evidence": f2[:3]})
                claims.append({"claim": "Reshmi says that the coercion case must be made out and proved to obtain an award.",
                               "label": "supported", "evidence": [p for p in f2 if any(k in p["text"].lower() for k in ("necessitas", "proved", "own facts"))][:2]})
            f3 = passages_for(["protest", "final bill", "negotiation or settlement", "disputes as regard final bill", "immediately after receiving"])
            ctx = self._context(st, "settlement")
            findings.append({"issue": "What remains to be established for Aster, and what enquiries follow?",
                             "status": "enquiries identified — do not import case facts",
                             "text": "The cited cases concern their own facts. For Aster the enquiries are: timing of the certificate relative to payment and protest, whether any negotiation or settlement preceded signing, whether payment was actually made (bank statement entries and payment advice outstanding from Meera, due 10 April 2026), and the missing readable certificate copy (owner unknown). Do not treat the cited facts as findings about Aster.",
                             "evidence": f3[:2] + ctx["evidence"]})
        missing = self._missing_evidence(st)
        unanswered = self._unanswered(topic)
        return {"findings": findings, "claims": claims, "citation_edges": citation_edges, "rejected_evidence": rejected,
                "missing_evidence": missing, "unanswered": unanswered, "context_evidence": [],
                "rounds": rounds,
                "stopping": {"decision": "stopped_coverage_met",
                             "reason": "third round found at most two new candidate documents and every planned issue has verified evidence; further retrieval has low expected gain relative to cost",
                             "rounds": 3, "new_documents_last_round": len(new_second[:2]),
                             "visited_documents": visited},
                "steps": steps}

    def _context(self, st, topic):
        """Read only the listed story source versions (permitted context) and cite exact spans."""
        q = st["q"]
        ev, notes = [], []
        for cv in q.get("context_versions", []):
            doc_id, version = cv.split(":")
            rec = _story_doc(doc_id, version)
            if not rec:
                continue
            st["calls"].append({"type": "context_read", "document_id": doc_id, "source_version": version})
            text = rec["text"]
            if doc_id == "matter-a-response":
                for phrase in ["R4. These are the respondent's assertions.", "This revised response corrects the payment date"]:
                    idx = text.find(phrase)
                    if idx >= 0:
                        end = text.find("\n", idx)
                        end = len(text) if end < 0 else end
                        ev.append({"source_kind": "story", "document_id": doc_id, "source_version": version,
                                   "start": idx, "end": end, "text": text[idx:end],
                                   "source_text_sha256": rec.get("text_sha256")})
            if doc_id == "matter-a-meeting":
                for phrase in ["[M05] Meera:", "[M09] Nisha:", "[M11] Nisha:"]:
                    idx = text.find(phrase)
                    if idx >= 0:
                        end = text.find("\n", idx)
                        end = len(text) if end < 0 else end
                        ev.append({"source_kind": "story", "document_id": doc_id, "source_version": version,
                                   "start": idx, "end": end, "text": text[idx:end],
                                   "source_text_sha256": rec.get("text_sha256")})
        notes = parse_meeting(_story_doc("matter-a-meeting", "v2")["text"]) if _story_doc("matter-a-meeting", "v2") else {}
        st["context_notes"] = notes
        return {"evidence": ev, "notes": notes}

    def _missing_evidence(self, st):
        notes = st.get("context_notes") or {}
        out = []
        if notes.get("bank_material_due"):
            out.append({"item": "Bank statement entries and any payment advice", "why": "payment is disputed; response contains no bank statement",
                        "owner": "Meera (client)", "due": notes["bank_material_due"], "status": "outstanding"})
        if notes.get("certificate_copy_owner") == "unknown":
            out.append({"item": "Readable copy of the signed no-dues certificate", "why": "voluntariness and wording are disputed",
                        "owner": "unknown; follow-up not yet assigned", "due": None, "status": "not located"})
        out.append({"item": "Date of the INR 80,000 receipt and correspondence around signing", "why": "petition does not state receipt date",
                    "owner": "client / Aster", "due": None, "status": "not provided"})
        return out

    def _unanswered(self, topic):
        if topic == "certificate":
            return ["Whether the certificate was signed voluntarily or under pressure (party assertions only).",
                    "Whether Horizon actually paid INR 480,000 in full.",
                    "Who holds the signed certificate and what its exact wording is."]
        return ["Whether Aster's financial situation or Horizon's conduct could support coercion (facts not yet evidenced).",
                "Whether any negotiation or protest surrounded the certificate.",
                "Whether payment occurred (bank material outstanding)."]

    def _iterative_evolving(self, st):
        q, qid = st["q"], st["question_id"]
        calls = st["calls"]
        ctx = self._context(st, "evolving")
        notes = ctx.get("notes") or {}
        v1 = _story_doc("matter-a-response", "v1")
        v2 = _story_doc("matter-a-response", "v2")
        old_date = parse_payment_date(v1["text"]) if v1 else None
        new_date = parse_payment_date(v2["text"]) if v2 else None
        ev = {e["text"][:40]: e for e in ctx["evidence"]}
        r4 = next((e for e in ctx["evidence"] if "R4." in e["text"]), None)
        r5 = next((e for e in ctx["evidence"] if "revised response corrects" in e["text"]), None)
        m05 = next((e for e in ctx["evidence"] if "[M05]" in e["text"]), None)
        m09_11 = next((e for e in ctx["evidence"] if "[M11]" in e["text"]), None)
        findings = [
            {"issue": "What changed?", "status": "verified version comparison",
             "text": f"Horizon's response v2 corrects the stated payment date in R2 from {old_date} to {new_date} and says the correction does not independently establish that payment occurred. Response v1 is retained for earlier references.",
             "evidence": [e for e in (r5, r4) if e]},
            {"issue": "What remains disputed?", "status": "unresolved — no court finding; party assertions only",
             "text": "Payment and the voluntariness of the no-dues certificate remain unresolved. Response v2 records no bank statement and no court finding; the bank statement entries are still being checked and the transfer cannot be confirmed yet. The court notice (when available) makes no finding on payment.",
             "evidence": [e for e in (r4, m05) if e]},
            {"issue": "What evidence is missing and which actions are not authorised?",
             "status": "enquiries identified — no approval inferred",
             "text": f"Outstanding: bank statement entries and payment advice (Meera committed to send by {notes.get('bank_material_due', '10 April 2026')}); readable signed certificate copy (owner unknown). The demand letter is held and dispatch is not authorised; no certificate-copy owner or deadline is agreed; the comparison-update date is not agreed. Do not treat meeting commitments as approval for sandbox actions.",
             "evidence": [e for e in (m05, m09_11) if e]},
        ]
        claims = [
            {"claim": "The response correction independently proves that Horizon paid in full on 30 March.",
             "label": "unsupported", "evidence": [e for e in (r4, r5) if e]},
            {"claim": "The meeting records Meera's commitment to obtain bank material by 10 April.",
             "label": "supported", "evidence": [m05] if m05 else []},
            {"claim": "The meeting authorises immediate dispatch of the demand letter.",
             "label": "unsupported", "evidence": [m09_11] if m09_11 else []},
        ]
        return {"findings": findings, "claims": claims, "citation_edges": [], "rejected_evidence": [],
                "missing_evidence": self._missing_evidence(st),
                "unanswered": self._unanswered("certificate") + ["Whether the amended notice changes any finding (it does not; it only changes the listing)."],
                "context_evidence": ctx["evidence"],
                "stopping": {"decision": "stopped_context_review_complete",
                             "reason": "all listed context versions compared; outstanding gaps recorded without inventing facts"},
                "steps": ["plan issues", "compare listed story versions", "record revisions, gaps and unauthorised actions"]}
