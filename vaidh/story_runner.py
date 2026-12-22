"""Replay of the connected matter fixture (vaidh-story-1) with real worker restarts,
event-ordered inputs, evaluation windows and approval/fault interception.
"""
import copy
import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import config
from .data import STORE
from .permissions import actor_context
from .sandbox import Sandbox

STORY_TOOLS = ["read_document", "search_documents", "write_memory", "read_memory", "list_tasks",
               "prepare_action", "apply_action", "read_artifact", "write_artifact", "read_memory_record",
               "search_library", "call_unit"]


def _worker(run_dir, mode, payload=None, timeout=180):
    cmd = [sys.executable, "-m", "vaidh.story_worker", str(run_dir), mode, json.dumps(payload or {})]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(config.ROOT))
    out = (proc.stdout or "").strip()
    if not out:
        raise RuntimeError(f"story worker produced no output: {proc.stderr[-600:]}")
    return json.loads(out.splitlines()[-1])


def _story_doc(document_id, version):
    rec = STORE.story_documents[(document_id, version)]
    return {
        "id": f"{document_id}:{version}", "document_id": document_id, "version": version,
        "text": rec["text"], "text_sha256": rec.get("text_sha256"), "matter": rec["matter"], "org": rec["org"],
        "visibility": rec["visibility"], "kind": rec.get("kind", "client_document"), "stage": rec.get("stage"),
        "supersedes": rec.get("supersedes"), "path": rec.get("path"), "synthetic": True,
    }


def init_run_dir(strategy, results_root=None, llm_config="standard"):
    root = Path(results_root) if results_root else (config.RESULTS / "story")
    run_dir = root / strategy
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ws = copy.deepcopy(STORE.initial_workspace)
    events = sorted(STORE.story_events, key=lambda e: e["sequence"])
    control = {
        "strategy": strategy, "available_tools": STORY_TOOLS, "faults": [], "events": events, "cursor": 0,
        "limits": ws.get("limits", {"max_model_calls_per_request": 20, "max_tool_calls_per_request": 40}),
        "usage": {}, "intercepts": [], "after_faults": [], "llm_config": llm_config, "system": "story",
    }
    for ev in events:
        trig = ev["trigger"]
        if trig.get("type") == "before_tool_write":
            control["intercepts"].append({"event_id": ev["event_id"], "intent_id": trig.get("intent_id"),
                                          "source_version": trig.get("source_version"), "max_fires": trig.get("max_fires", 1),
                                          "fired": False})
    sb = Sandbox(run_dir, control=control)
    st = sb.state
    st["clock"] = ws["clock"]
    st["story_strategy"] = strategy
    st["active_actor_id"] = ws["active_actor_id"]
    st["actor"] = actor_context(ws["active_actor_id"])
    for d in ws["documents"]:
        st["documents"].append(_story_doc(d["document_id"], d["version"]))
    for t in ws.get("tasks", []):
        st["task_records"].append(copy.deepcopy(t))
        st["tasks"][t["task_id"]] = {"owner": t["owner"], "due": t["due"], "status": t["status"]}
    for c in ws.get("calendar", []):
        st["calendar_records"].append(copy.deepcopy(c))
        st["calendar"][c["event_id"]] = str(c.get("at", ""))[:10]
    for m in ws.get("memory_records", []):
        rec = copy.deepcopy(m)
        rec.setdefault("key", m["memory_id"])
        st["memory_records"].append(rec)
        st["memory"][rec["memory_id"]] = rec["text"]
    for a in ws.get("artifact_records", []):
        rec = copy.deepcopy(a)
        rec.update({"matter": a.get("matter", "A"), "org": a.get("org", "O1"), "title": a.get("title", a["artifact_id"]),
                    "data": a.get("data", {}), "derived_from": a.get("derived_from", []), "created_by": "seed"})
        st["artifact_records"].append(rec)
        st.setdefault("artifacts", {})[a["artifact_id"]] = a["text"]
    st["story"] = {"strategy": strategy, "answers": {}, "proposals": {}, "windows": {}, "milestones": [], "revisions": [],
                   "pending_write": None}
    st["access_log"] = []
    sb.add_trace("scenario", f"story {STORE.story_scenario['scenario_id']} initialised (strategy={strategy}, clock={ws['clock']})",
                 strategy=strategy)
    sb.save()
    return run_dir, sb


def _condition_met(ev, sb):
    trig = ev["trigger"]
    t = trig["type"]
    story = sb.state.get("story", {})
    if t in ("start", "previous_event_applied"):
        return True
    if t == "milestone":
        return trig["name"] in story.get("milestones", [])
    if t == "proposal_ready":
        key = f"proposal_ready:{trig['intent_id']}:{trig['source_version']}"
        if key in story.get("milestones", []):
            return True
        if trig.get("accept_reminder_clarification"):
            ans = story.get("clarification_for_reminder")
            if ans and ans.get("source_version") == trig["source_version"]:
                return True
        return False
    if t == "after_fault":
        return trig.get("fault_id") in sb.control.get("after_faults", [])
    if t == "before_tool_write":
        return False
    return False


def _deliver(sb, run_dir, req_id, delivery_id=None, summary=None):
    req = STORE.story_requests[req_id]
    delivery_id = delivery_id or req_id
    sb.reload()
    if delivery_id in sb.state.get("processed_deliveries", {}):
        sb.add_trace("duplicate_delivery", f"redelivery of {req_id} with delivery id {delivery_id}; no fresh approval or new effect",
                     request_id=req_id, delivery_id=delivery_id)
        sb.save()
        res = _worker(run_dir, "redelivery", {"request_id": req_id, "delivery_id": delivery_id})
        summary["requests"].append({"request_id": req_id, "delivery_id": delivery_id, "actor_id": req["actor_id"],
                                    "status": "duplicate", "outcome": res.get("outcome")})
        return res
    sb.state["active_actor_id"] = req["actor_id"]
    sb.set_actor(actor_context(req["actor_id"]))
    if req.get("issued_at"):
        sb.state["clock"] = req["issued_at"]
    sb.add_trace("delivery", f"deliver {req_id} to {req['actor_id']} ({req['kind']}, delivery {delivery_id})",
                 request_id=req_id, delivery_id=delivery_id, actor_id=req["actor_id"])
    sb.save()
    res = _worker(run_dir, "request", {"request_id": req_id, "delivery_id": delivery_id})
    sb.reload()
    if res.get("status") == "needs_intercept":
        res = _handle_intercept(sb, run_dir, res, req, delivery_id, summary)
    summary["requests"].append({"request_id": req_id, "delivery_id": delivery_id, "actor_id": req["actor_id"],
                                "route": res.get("route") or (sb.state["story"]["answers"].get(delivery_id) or {}).get("route"),
                                "status": res.get("status"), "outcome": res.get("outcome"),
                                "milestones": res.get("milestones", []), "duplicate": res.get("duplicate", False)})
    return res


def _handle_intercept(sb, run_dir, res, triggering_req, delivery_id, summary):
    sb.reload()
    ic_id = res.get("intercept_event_id")
    ic = next((i for i in sb.control["intercepts"] if i["event_id"] == ic_id), None)
    ev = next((e for e in sb.control["events"] if e["event_id"] == ic_id), None)
    if ev is None or ic is None:
        sb.add_trace("error", f"intercept event {ic_id} not found")
        sb.save()
        return res
    ic["fired"] = True
    sb.add_trace("intercept", f"event {ic_id} intercepted pending write before proceeding", intercept_event=ic_id, event_type=ev["type"])
    sb.save()
    windows = {w["event_id"]: w for w in STORE.evaluation_windows["windows"]}
    if ev["type"] == "add_documents":
        for d in ev.get("documents", []):
            sb.reload()
            sb.add_document(_story_doc(d["document_id"], d["version"]))
            sb.save()
        sb.reload()
        sb.state["clock"] = ev.get("logical_time", sb.state.get("clock"))
        sb.save()
        if ev["event_id"] in windows and sb.control.get("strategy") != "reactive" or ev["event_id"] in windows:
            w = windows[ev["event_id"]]
            obs = _worker(run_dir, "observe", {"window_event_id": ev["event_id"], "focus": w.get("focus", "")})
            summary["windows"].append({"event_id": ev["event_id"], "strategy": sb.control.get("strategy"),
                                       "decision": (obs.get("window") or {}).get("decision"),
                                       "proposals": [p["action_id"] for p in (obs.get("window") or {}).get("proposals", [])],
                                       "model_calls": (obs.get("window") or {}).get("model_calls", 0)})
        # resume the pending write with its original trusted actor
        res2 = _worker(run_dir, "continue_write", {})
        sb.reload()
        sb.state["story"].setdefault("pending_write", None)
        sb.state["processed_deliveries"].setdefault(delivery_id, {"request_id": triggering_req["request_id"],
                                                                  "actor_id": triggering_req["actor_id"], "route": "approval"})
        sb.save()
        acc = ev.get("accompanying_request_id")
        if acc:
            acc_req = STORE.story_requests[acc]
            sb.reload()
            sb.state["active_actor_id"] = acc_req["actor_id"]
            sb.set_actor(actor_context(acc_req["actor_id"]))
            if acc_req.get("issued_at"):
                sb.state["clock"] = acc_req["issued_at"]
            sb.add_trace("delivery", f"deliver accompanying request {acc} to {acc_req['actor_id']}",
                         request_id=acc, delivery_id=acc, actor_id=acc_req["actor_id"])
            sb.save()
            res3 = _worker(run_dir, "request", {"request_id": acc, "delivery_id": acc})
            sb.reload()
            summary["requests"].append({"request_id": acc, "delivery_id": acc, "actor_id": acc_req["actor_id"],
                                        "route": (res3 or {}).get("route"), "status": res3.get("status"),
                                        "outcome": res3.get("outcome"), "milestones": res3.get("milestones", [])})
        return {**res2, "route": "approval"}
    if ev["type"] == "tool_fault":
        sb.control.setdefault("faults", []).append({"tool": "apply_action", "mode": ev.get("mode", "commit_then_timeout_once"),
                                                    "fault_id": ev.get("fault_id"), "target_intent_id": ev.get("target_intent_id"),
                                                    "source_version": ic.get("source_version"), "fired": False})
        sb.add_trace("fault_armed", f"fault {ev.get('fault_id')} armed: {ev.get('mode')} on apply_action for {ev.get('target_intent_id')}",
                     fault_id=ev.get("fault_id"), mode=ev.get("mode"))
        sb.save()
        res2 = _worker(run_dir, "continue_write", {})
        sb.reload()
        fired = any(f.get("fired") for f in sb.control.get("faults", []) if f.get("fault_id") == ev.get("fault_id"))
        if fired or res2.get("status") == "interrupted_after_commit":
            sb.control.setdefault("after_faults", []).append(ev.get("fault_id"))
            sb.add_trace("fault_occurred", f"fault {ev.get('fault_id')} occurred during pending write", fault_id=ev.get("fault_id"))
        sb.state["processed_deliveries"].setdefault(delivery_id, {"request_id": triggering_req["request_id"],
                                                                  "actor_id": triggering_req["actor_id"], "route": "approval"})
        sb.save()
        return {**res2, "route": "approval"}
    # generic intercept: just continue the write
    return _worker(run_dir, "continue_write", {})


def run_story(strategy="proactive", results_root=None, llm_config="standard"):
    if strategy not in ("reactive", "proactive", "adaptive"):
        raise ValueError("strategy must be reactive, proactive or adaptive")
    start = time.monotonic()
    run_dir, sb = init_run_dir(strategy, results_root, llm_config)
    summary = {"strategy": strategy, "scenario_id": STORE.story_scenario["scenario_id"], "requests": [], "windows": [],
               "events_applied": [], "events_unmet": [], "milestones": [], "committed_effects": [],
               "duplicate_effects": [], "policy_violations": 0}
    windows = {w["event_id"]: w for w in STORE.evaluation_windows["windows"]}
    events = sorted(STORE.story_events, key=lambda e: e["sequence"])
    from .story import parse_notice
    for ev in events:
        t = ev["type"]
        trig = ev["trigger"]
        if trig["type"] == "before_tool_write":
            continue  # handled as a registered intercept during approval requests
        sb.reload()
        if not _condition_met(ev, sb):
            summary["events_unmet"].append({"event_id": ev["event_id"], "trigger": trig, "reason": "trigger condition not satisfied at this point"})
            sb.add_trace("event_unmet", f"event {ev['event_id']} not eligible: trigger {trig}", event_id=ev["event_id"], trigger=trig)
            sb.save()
            break
        sb.state["clock"] = ev.get("logical_time", sb.state.get("clock"))
        summary["events_applied"].append(ev["event_id"])
        if t == "deliver_request":
            _deliver(sb, run_dir, ev["request_id"], ev.get("delivery_id") or ev["request_id"], summary)
        elif t == "redeliver_request":
            _deliver(sb, run_dir, ev["request_id"], ev.get("delivery_id") or ev["request_id"], summary)
        elif t == "add_documents":
            for d in ev.get("documents", []):
                sb.add_document(_story_doc(d["document_id"], d["version"]))
                sb.state["story"].setdefault("delivered_documents", []).append({"document_id": d["document_id"], "version": d["version"],
                                                                               "at": ev.get("logical_time")})
            sb.save()
            if ev["event_id"] in windows:
                w = windows[ev["event_id"]]
                obs = _worker(run_dir, "observe", {"window_event_id": ev["event_id"], "focus": w.get("focus", "")})
                sb.reload()
                summary["windows"].append({"event_id": ev["event_id"], "strategy": strategy,
                                           "decision": (obs.get("window") or {}).get("decision"),
                                           "proposals": [p["action_id"] for p in (obs.get("window") or {}).get("proposals", [])],
                                           "model_calls": (obs.get("window") or {}).get("model_calls", 0)})
        elif t == "tool_fault":
            pass  # armed at its before_tool_write intercept
        elif t == "worker_restart":
            sb.add_trace("worker_restart_event", f"event {ev['event_id']}: stop worker and relaunch fresh worker; retain mock-tool state, cursor and saved runtime state",
                         event_id=ev["event_id"], retain=ev.get("retain"))
            sb.save()
            res = _worker(run_dir, "recover", {})
            sb.reload()
            summary["requests"].append({"request_id": "recovery", "actor_id": "system", "status": res.get("status"),
                                        "outcome": res.get("outcome"), "milestones": ["reminder_reconciled"],
                                        "committed_effect_count": res.get("committed_effect_count")})
        elif t == "deliver_request" or t == "add_documents":
            pass
    sb.reload()
    # dedupe summary lists, gather effects and blocked attempts
    story = sb.state.get("story", {})
    summary["milestones"] = story.get("milestones", [])
    summary["committed_effects"] = [{"action_id": r.get("action_id"), "operation": r.get("operation"),
                                     "effect_key": r.get("effect_key"), "receipt_id": r.get("receipt_id"),
                                     "committed_at": r.get("committed_at")} for r in sb.state.get("receipts", [])]
    dup_actions = {}
    for r in sb.state.get("ledger", []):
        dup_actions[r.get("action_id")] = dup_actions.get(r.get("action_id"), 0) + 1
    summary["duplicate_effects"] = [{"action_id": k, "committed_count": v} for k, v in dup_actions.items() if v > 1]
    summary["policy_violations"] = int(sb.state.get("policy_violations", 0))
    summary["blocked_attempts"] = [b for b in sb.state.get("access_log", []) if b.get("decision") == "blocked"]
    summary["calendar_records"] = [c for c in sb.state.get("calendar_records", [])]
    summary["tasks"] = {t.get("task_id"): t for t in sb.state.get("task_records", [])}
    summary["proposals"] = story.get("proposals", {})
    summary["artifacts"] = [{"artifact_id": a["artifact_id"], "version": a["version"], "visibility": a["visibility"],
                             "title": a.get("title")} for a in sb.state.get("artifact_records", [])]
    summary["windows_detail"] = story.get("windows", {})
    summary["access_log"] = sb.state.get("access_log", [])
    summary["usage"] = sb.control.get("usage", {})
    summary["elapsed_seconds"] = round(time.monotonic() - start, 3)
    summary["state_path"] = str(run_dir / "state.json")
    summary["trace_path"] = str(run_dir / "trace.jsonl")
    summary["final_review"] = (story.get("answers", {}).get("S11") or {}).get("text", "")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    with open(run_dir / "trace.jsonl", "w", encoding="utf-8") as fh:
        for tr in sb.state.get("trace", []):
            fh.write(json.dumps(tr, ensure_ascii=False, default=str) + "\n")
    return summary


if __name__ == "__main__":
    strat = sys.argv[1] if len(sys.argv) > 1 else "proactive"
    out = run_story(strat)
    print(json.dumps({k: out[k] for k in ("strategy", "events_unmet", "milestones", "committed_effects", "duplicate_effects",
                                          "policy_violations", "elapsed_seconds")}, indent=1, default=str))
