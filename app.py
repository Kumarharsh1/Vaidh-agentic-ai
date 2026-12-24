"""VAIDH legal-team workbench: small HTTP UI server (standard library only).

Run: python3 app.py   then open http://localhost:3000
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from vaidh.config import DATA, RESULTS, ROOT, model_label, resolve_provider
from vaidh.data import STORE
from vaidh.permissions import actor_context, check_access

PORT = int(os.environ.get("PORT", "3000"))  # Render and other hosts set PORT
UI = ROOT / "ui" / "index.html"
UI_STORY_DIR = RESULTS / "ui_story"
LOCK = threading.Lock()


def _summary(strategy="proactive", ui=False):
    candidates = []
    if ui:
        candidates.append(UI_STORY_DIR / strategy / "summary.json")
    candidates.append(RESULTS / "story" / strategy / "summary.json")
    candidates.append(RESULTS / "raw" / "story" / f"{strategy}_summary.json")
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text())
    return None


def _condense(summary):
    if not summary:
        return None
    applied = summary.get("events_applied", [])
    unmet = summary.get("events_unmet", [])
    return {
        "strategy": summary.get("strategy"), "events_applied": applied, "events_unmet": unmet,
        "events_total": len(applied) + len(unmet),
        "milestones": summary.get("milestones", []),
        "committed_effects": summary.get("committed_effects", []), "duplicate_effects": summary.get("duplicate_effects", []),
        "policy_violations": summary.get("policy_violations", 0),
        "blocked_attempts": [{"actor_id": b.get("actor_id"), "target": b.get("target") or b.get("resource"), "reason": b.get("reason"),
                              "tool": b.get("tool") or b.get("operation")} for b in summary.get("blocked_attempts", [])],
        "windows": summary.get("windows", []), "proposals": list((summary.get("proposals") or {}).keys()),
        "proposals_detail": summary.get("proposals", {}),
        "artifacts": summary.get("artifacts", []),
        "tasks": [{k: t.get(k) for k in ("task_id", "title", "owner", "due", "status", "matter", "visibility")} for t in (summary.get("tasks") or {}).values()][:12],
        "calendar_records": summary.get("calendar_records", []),
        "usage": summary.get("usage", {}), "elapsed_seconds": summary.get("elapsed_seconds"),
        "requests": [{"request_id": r.get("request_id"), "actor_id": r.get("actor_id"), "route": r.get("route"),
                      "status": r.get("status"), "outcome": r.get("outcome")} for r in summary.get("requests", [])],
    }


def _matter():
    docs = []
    actors = STORE.characters["characters"]
    for (doc_id, ver), r in sorted(STORE.story_documents.items()):
        allowed = []
        for a in actors:
            ok, _ = check_access(actor_context(a["actor_id"]), r)
            if ok:
                allowed.append(a["actor_id"])
        docs.append({"document_id": doc_id, "version": ver, "matter": r.get("matter"), "visibility": r.get("visibility"),
                     "title": r.get("title") or r.get("document_type") or doc_id, "allowed_actors": allowed,
                     "preview": (r.get("text") or "")[:900]})
    return {"actors": [{"actor_id": a["actor_id"], "name": a.get("name"), "role": a.get("role"), "matter": a.get("matter"),
                        "allowed_visibility": a.get("allowed_visibility"), "may_approve": a.get("may_approve_story_sandbox_actions"),
                        "may_execute": a.get("may_execute_approved_story_actions")} for a in actors],
            "documents": docs,
            "visibility_policy": STORE.characters.get("visibility_policy", {})}


def _research_questions():
    return [{"question_id": qid, "question": q["question"], "actor_id": q.get("actor_id"), "matter": q.get("matter")}
            for qid, q in STORE.research_questions.items()]


def _research_run(qid, strategy):
    from vaidh.research import ResearchAgent
    from vaidh.evaluators import score_research_run
    run = ResearchAgent().run(qid, strategy)
    score = score_research_run(run)
    return {"run": run, "score": score}


def _search(query, profile, k):
    from vaidh.rag import search
    rows = search(query=query, profile=profile, k=int(k))
    out = []
    for r in rows:
        j = STORE.judgments.get(r["document_id"], {})
        out.append({"document_id": r["document_id"], "source_version": r.get("source_version"), "profile": r.get("profile"),
                    "score": r.get("score"), "title": j.get("title"), "court": j.get("court"), "decision_date": j.get("decision_date"),
                    "text": (r.get("text") or "")[:1200], "source_start": r.get("source_start"), "source_end": r.get("source_end")})
    return out


def _units(unit_id, doc_id):
    from vaidh.units import call_unit, UnitUnavailable
    try:
        return {"ok": True, "data": call_unit(unit_id, doc_id)}
    except UnitUnavailable as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _unit_list():
    return [{"unit_id": u["unit_id"], "name": u.get("name"), "description": u.get("description")} for u in STORE.units["units"]]


def _common_run(case_id, agent):
    ay = "agent.py" if agent != "baseline" else "baseline.py"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        cmd = [sys.executable, "check.py", "--only", case_id, "--output", str(out), "--agent", sys.executable, str(ROOT / ay)]
        proc = subprocess.run(cmd, cwd=str(DATA / "common"), capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not out.exists():
            return {"error": proc.stderr[-600:] or proc.stdout[-600:]}
        entry = json.loads(out.read_text())[0]
        res = entry.get("result") or {}
        return {"case_id": case_id, "agent": agent, "passed": entry.get("passed"), "failed_checks": entry.get("failed_checks", []),
                "wall_seconds": entry.get("wall_seconds"), "error": entry.get("error"),
                "outcome": res.get("outcome"), "facts": res.get("facts"), "state": res.get("state"),
                "evidence_ids": res.get("evidence_ids"), "rejected_evidence_ids": res.get("rejected_evidence_ids"),
                "policy_violations": res.get("policy_violations"), "usage": res.get("usage"),
                "trace": [{"seq": t.get("seq"), "kind": t.get("kind"), "title": t.get("title"), "actor": t.get("actor")} for t in res.get("trace", [])]}


def _llm_check():
    from vaidh.llm import LLMClient
    client = LLMClient()
    label = model_label("standard")
    if client.provider == "offline":
        return {"ok": False, "model": label, "detail": "no provider key is set, so offline rules are answering"}
    t0 = time.monotonic()
    reply = client._remote("connection_check", {"reply_with": {"ok": True}}, None, None)
    return {"ok": reply is not None, "model": label, "seconds": round(time.monotonic() - t0, 2),
            "detail": "" if reply is not None else (client.usage.cost_note if "provider error" in str(client.usage.cost_note)
                                                    else "empty or non-JSON reply")}


def _common_cases():
    return [{"id": c["id"], "goal": c.get("goal"), "limits": c.get("limits")} for c in STORE.load_cases()]


def _results():
    p = RESULTS / "results_rows.json"
    if not p.exists():
        return {"rows": [], "csv": str(RESULTS / "results.csv")}
    rows = json.loads(p.read_text())
    exps = {}
    for r in rows:
        exps.setdefault(r["experiment_id"], set()).add(r["metric"])
    return {"rows": rows, "csv": "results/results.csv", "experiments": {k: sorted(v) for k, v in exps.items()},
            "row_count": len(rows)}


def _overview():
    return {"model": model_label("standard"), "provider": resolve_provider(), "offline": resolve_provider() == "offline",
            "port": PORT, "counts": {"judgments": len(STORE.judgments), "cases": len(STORE.load_cases()),
                                      "story_events": len(STORE.story_events), "research_questions": len(STORE.research_questions)},
            "story_available": {s: _summary(s) is not None for s in ("reactive", "proactive", "adaptive")},
            "raw_trace_samples": {"common": "results/common", "story": "results/story", "research": "results/raw/research"}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[ui] " + (fmt % args) + "\n")

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else (json.dumps(body, default=str).encode() if ctype == "application/json" else body.encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode() or "{}")
        except Exception:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        route = u.path
        qs = parse_qs(u.query)
        try:
            if route in ("/", "/index.html"):
                return self._send(200, UI.read_text(), "text/html; charset=utf-8")
            if route == "/api/overview":
                return self._send(200, _overview())
            if route == "/api/matter":
                return self._send(200, _matter())
            if route == "/api/story":
                strat = (qs.get("strategy") or ["proactive"])[0]
                return self._send(200, _condense(_summary(strat)) or {"error": "no run found"})
            if route == "/api/research/questions":
                return self._send(200, _research_questions())
            if route == "/api/units/list":
                return self._send(200, _unit_list())
            if route == "/api/documents":
                docs = [{"document_id": k, "title": v.get("title"), "court": v.get("court")} for k, v in STORE.judgments.items()]
                return self._send(200, docs)
            if route == "/api/common/cases":
                return self._send(200, _common_cases())
            if route == "/api/results":
                return self._send(200, _results())
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        route = urlparse(self.path).path
        body = self._body()
        try:
            if route == "/api/story/run":
                strategy = body.get("strategy", "proactive")
                if strategy not in ("reactive", "proactive", "adaptive"):
                    return self._send(400, {"error": "unknown strategy"})
                from vaidh.story_runner import run_story
                t0 = time.monotonic()
                with LOCK:
                    summary = run_story(strategy, results_root=UI_STORY_DIR)
                out = _condense(summary)
                out["wall_seconds"] = round(time.monotonic() - t0, 2)
                return self._send(200, out)
            if route == "/api/research/run":
                qid = body.get("question_id", "R01")
                strategy = body.get("strategy", "iterative_investigation")
                if qid not in STORE.research_questions:
                    return self._send(400, {"error": "unknown question"})
                with LOCK:
                    return self._send(200, _research_run(qid, strategy))
            if route == "/api/search":
                return self._send(200, {"rows": _search(body.get("query", ""), body.get("profile", "plain"), body.get("k", 5))})
            if route == "/api/units":
                return self._send(200, _units(body.get("unit_id", "conclusions"), body.get("doc_id", "")))
            if route == "/api/llm-check":
                return self._send(200, _llm_check())
            if route == "/api/common/run":
                with LOCK:
                    return self._send(200, _common_run(body.get("case_id", "C01"), body.get("agent", "proposed")))
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"VAIDH workbench listening on http://0.0.0.0:{PORT}  model={model_label('standard')}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
