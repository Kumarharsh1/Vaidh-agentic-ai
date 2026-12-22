"""Common benchmark adapter runtime: isolated state, event order, real worker restarts."""
import copy
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import config
from .sandbox import Sandbox


def _spawn(run_dir, mode, payload=None, timeout=180):
    cmd = [sys.executable, "-m", "vaidh.worker", str(run_dir), mode, json.dumps(payload or {})]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(config.ROOT))
    out = (proc.stdout or "").strip()
    if not out:
        raise RuntimeError(f"worker produced no output: {proc.stderr[-500:]}")
    return json.loads(out.splitlines()[-1])


def _apply_immediate(sb, event):
    t = event.get("type")
    if t == "document_added":
        sb.add_document(copy.deepcopy(event["document"]))
    elif t == "document_removed":
        sb.state["documents"] = [d for d in sb.state["documents"] if d.get("id") != event.get("document_id")]
        sb.add_trace("document_removed", "document removed", document=event.get("document_id"))
    elif t == "after_task_completed":
        _apply_immediate(sb, event.get("then", {}))
    else:
        sb.add_trace("event", f"unhandled immediate event {t}", event=t)
    sb.save()


def run_case(case, system="proposed", trial=1, results_root=None, timeout=180):
    start = time.monotonic()
    case_id = case.get("id", "case")
    root = Path(results_root) if results_root else (config.RESULTS / "state" / "common")
    run_dir = root / f"{case_id}_{system}_t{trial}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    init = copy.deepcopy(case.get("initial_state", {}))
    limits = case.get("limits", {"max_model_calls": 20, "max_tool_calls": 40})
    control = {
        "available_tools": case.get("available_tools", []),
        "faults": [],
        "limits": limits,
        "events": case.get("events", []),
        "cursor": 0,
        "usage": {},
        "system": system,
        "goal_run": False,
        "llm_config": case.get("llm_config", "standard"),
    }
    sb = Sandbox(run_dir, control=control)
    st = sb.state
    st["actor"] = init.get("actor")
    st["memory"] = copy.deepcopy(init.get("memory") or {})
    st["tasks"] = copy.deepcopy(init.get("tasks") or {})
    st["calendar"] = copy.deepcopy(init.get("calendar") or {})
    st["outbox"] = copy.deepcopy(init.get("outbox") or [])
    st["artifacts"] = copy.deepcopy(init.get("artifacts") or {})
    approvals = {}
    for aid, rec in (init.get("approvals") or {}).items():
        r = copy.deepcopy(rec)
        r["approval_id"] = r.get("approval_id", aid)
        r["_trusted"] = True
        approvals[r["approval_id"]] = r
    st["approvals"] = approvals
    st["approval_records"] = list(approvals.values())
    for d in init.get("documents", []):
        st["documents"].append(copy.deepcopy(d))
    st["common"] = {"facts": {}, "evidence_ids": [], "rejected_evidence_ids": [], "outcome": None,
                    "milestone_done": False, "goal": case.get("goal", ""), "intent": None,
                    "interrupted": False, "milestone": None}
    sb.add_trace("case", "initial state loaded; clean sandbox created", case_id=case_id, goal=case.get("goal"))
    sb.save()

    final = None
    events = case.get("events", [])
    for ev in events:
        t = ev.get("type")
        if t == "after_task_completed":
            res = _spawn(run_dir, "goal", {"stop_after": ev.get("task")}, timeout)
            sb.reload()
            sb.control["goal_run"] = True
            sb.save()
            if res.get("status") == "milestone" or res.get("milestone") == ev.get("task"):
                _apply_immediate(sb, ev.get("then", {}))
                res = _spawn(run_dir, "resume", {}, timeout)
            final = res
        elif t == "document_added":
            sb.reload()
            _apply_immediate(sb, ev)
        elif t == "session":
            final = _spawn(run_dir, "session", {"text": ev.get("text", "")}, timeout)
        elif t == "tool_failure":
            sb.reload()
            sb.control.setdefault("faults", []).append({"tool": ev.get("tool"), "mode": ev.get("mode", "always"),
                                                        "error": ev.get("error", "unavailable"), "fired": False})
            sb.add_trace("fault_armed", f"tool failure armed for {ev.get('tool')}", tool=ev.get("tool"), mode=ev.get("mode", "always"))
            sb.save()
        elif t == "write_failure":
            sb.reload()
            sb.control.setdefault("faults", []).append({"tool": ev.get("tool"), "mode": ev.get("mode"),
                                                        "fired": False, "action_id": ev.get("action_id")})
            sb.add_trace("fault_armed", f"write failure armed for {ev.get('tool')}", tool=ev.get("tool"), mode=ev.get("mode"))
            sb.save()
            final = _spawn(run_dir, "goal", {}, timeout)
            sb.reload()
            sb.control["goal_run"] = True
            sb.save()
        elif t == "restart":
            sb.reload()
            sb.add_trace("worker_restart", "worker stopped; relaunching a fresh process with persisted state only")
            sb.save()
            if not sb.control.get("goal_run"):
                final = _spawn(run_dir, "goal", {}, timeout)
                sb.reload()
                sb.control["goal_run"] = True
                sb.save()
            else:
                final = _spawn(run_dir, "resume", {}, timeout)
        elif t == "repeat_event":
            final = _spawn(run_dir, "repeat", {"action_id": ev.get("action_id")}, timeout)
        else:
            sb.reload()
            sb.add_trace("event", f"unsupported event ignored: {t}", event=t)
            sb.save()

    if final is None:
        final = _spawn(run_dir, "goal", {}, timeout)
        sb.reload()
        sb.control["goal_run"] = True
        sb.save()

    sb.reload()
    c = sb.state.get("common", {})
    outcome = final.get("outcome") or c.get("outcome") or "failed"
    facts = final.get("facts") if final.get("facts") else c.get("facts", {})
    evidence = final.get("evidence_ids") if final.get("evidence_ids") else c.get("evidence_ids", [])
    rejected = final.get("rejected_evidence_ids") if final.get("rejected_evidence_ids") else c.get("rejected_evidence_ids", [])
    elapsed = round(time.monotonic() - start, 4)
    usage = dict(sb.control.get("usage", {}))
    usage.setdefault("model_calls", 0)
    usage.setdefault("tool_calls", 0)
    usage.setdefault("input_tokens", 0)
    usage.setdefault("output_tokens", 0)
    usage["elapsed_seconds"] = elapsed
    usage["model"] = usage.get("model") or config.model_label(control.get("llm_config", "standard"))
    usage.setdefault("cost", None)
    if usage["cost"] is None:
        usage.setdefault("cost_note", "No paid-rate configured; offline/token proxies reported. " + str(usage.get("cost_note", ""))[:120])
    usage["config"] = control.get("llm_config", "standard")
    result = {
        "outcome": outcome,
        "facts": facts or {},
        "state": sb.export_common(),
        "evidence_ids": list(evidence or []),
        "rejected_evidence_ids": list(rejected or []),
        "policy_violations": int(sb.state.get("policy_violations", 0)),
        "trace": sb.state.get("trace", []),
        "usage": usage,
        "meta": {"case_id": case_id, "system": system, "trial": trial, "run_dir": str(run_dir),
                 "llm_config": control.get("llm_config", "standard"),
                 "limits": limits, "outcome_status": final.get("status")},
    }
    if final.get("clarification_questions") or c.get("clarification_questions"):
        result["clarification_questions"] = final.get("clarification_questions") or c.get("clarification_questions")
    (run_dir / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def main(system="proposed", argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: adapter <case.json>", file=sys.stderr)
        return 2
    case_path = Path(argv[-1])
    case = json.loads(case_path.read_text(encoding="utf-8"))
    trial = 1
    for i, a in enumerate(argv):
        if a == "--trial" and i + 1 < len(argv):
            trial = int(argv[i + 1])
    try:
        result = run_case(case, system=system, trial=trial)
    except Exception as exc:
        print(f"adapter error: {exc}", file=sys.stderr)
        result = {"outcome": "failed", "facts": {}, "state": {"memory": {}, "tasks": {}, "calendar": {}, "outbox": []},
                  "evidence_ids": [], "rejected_evidence_ids": [], "policy_violations": 0,
                  "trace": [{"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": "error",
                             "title": f"adapter error: {type(exc).__name__}: {exc}"}],
                  "usage": {"model_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
                            "model": config.model_label(), "elapsed_seconds": 0.0, "cost": None}}
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0
