"""Persistent sandbox state, approval validation, mock tool effects and restored workers.

State lives in a run directory as JSON. A fresh worker process loads only this state
and the control file (event cursor / fault switches). Nothing here reads evaluation files.
"""
import copy
import datetime as _dt
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .permissions import check_access, normalize_actor, can_approve, can_execute
from .llm import Usage


class PermissionDenied(Exception):
    def __init__(self, reason, record=None):
        super().__init__(reason)
        self.reason = reason
        self.record = record


def now_iso(clock=None):
    if clock:
        return clock
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def payload_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


class Sandbox:
    def __init__(self, run_dir, control=None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.control_path = self.run_dir / "control.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = self._empty_state()
        if control is not None:
            self.control = control
        elif self.control_path.exists():
            self.control = json.loads(self.control_path.read_text(encoding="utf-8"))
        else:
            self.control = {"available_tools": [], "faults": [], "limits": {}, "events": [], "cursor": 0, "usage": {}, "system": "proposed"}

    @staticmethod
    def _empty_state():
        return {
            "schema": "vaidh-sandbox-1",
            "clock": None,
            "actor": None,
            "documents": [],
            "memory": {},
            "memory_records": [],
            "tasks": {},
            "task_records": [],
            "calendar": {},
            "calendar_records": [],
            "outbox": [],
            "artifacts": {},
            "artifact_records": [],
            "approvals": {},
            "approval_records": [],
            "proposals": {},
            "ledger": [],
            "receipts": [],
            "pending_transactions": [],
            "trace": [],
            "access_log": [],
            "policy_violations": 0,
            "usage_log": [],
            "session_history": [],
            "processed_deliveries": {},
            "story": {
                "strategy": None,
                "running_brief": {},
                "flagged_changes": [],
                "delivered_requests": [],
                "delivered_documents": [],
                "revisions": [],
                "accountability": {},
            },
        }

    # ---- persistence ----
    def save(self):
        _atomic_write(self.state_path, self.state)
        _atomic_write(self.control_path, self.control)

    def reload(self):
        self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.control = json.loads(self.control_path.read_text(encoding="utf-8"))

    def add_trace(self, _kind, _title, actor=None, **fields):
        clock = self.state.get("clock")
        entry = {
            "seq": len(self.state["trace"]) + 1,
            "timestamp": now_iso(clock),
            "kind": _kind,
            "title": _title,
            "actor": actor if actor is not None else (self.state.get("actor") or {}).get("actor_id") if isinstance(self.state.get("actor"), dict) else self.state.get("actor"),
        }
        entry.update(fields)
        self.state["trace"].append(entry)
        return entry

    def record_usage(self, usage_snapshot, phase=""):
        self.state["usage_log"].append({"phase": phase, **usage_snapshot})

    def add_usage(self, extra):
        """Accumulate usage counters in control so restarts and worker processes report totals."""
        cur = self.control.setdefault("usage", {})
        for k in ("model_calls", "tool_calls", "input_tokens", "output_tokens", "cache_hits", "offline_fallbacks"):
            cur[k] = int(cur.get(k, 0)) + int(extra.get(k, 0) or 0)
        cur["elapsed_seconds"] = round(float(cur.get("elapsed_seconds", 0.0)) + float(extra.get("elapsed_seconds", 0.0) or 0.0), 4)
        for k in ("model", "cost", "cost_note", "config"):
            if extra.get(k) is not None:
                cur[k] = extra.get(k)
        self.save()

    # ---- documents and permissions ----
    def set_actor(self, actor):
        self.state["actor"] = actor
        self.add_trace("actor", "trusted actor context set", actor=(actor.get("actor_id") if isinstance(actor, dict) else actor))

    def actor(self):
        return self.state.get("actor")

    def add_document(self, doc, notify=True):
        doc = dict(doc)
        if not doc.get("id") and doc.get("document_id"):
            doc["id"] = doc["document_id"] + (":" + doc["version"] if doc.get("version") else "")
        existing = [d for d in self.state["documents"] if d.get("id") == doc.get("id")]
        if existing:
            self.state["documents"] = [d if d.get("id") != doc.get("id") else doc for d in self.state["documents"]]
        else:
            self.state["documents"].append(doc)
        if notify:
            self.add_trace("document_added", f"document available: {doc.get('id')}", document=doc.get("id"),
                           visibility=doc.get("visibility"), version=doc.get("version"))
        self.save()
        return doc

    def get_document(self, doc_id, include_forbidden=False, actor=None):
        doc = None
        for d in self.state["documents"]:
            if d.get("id") == doc_id:
                doc = d
        if doc is None:
            return None
        actor = actor or self.state.get("actor")
        if not include_forbidden:
            ok, reason = check_access(actor, doc)
            if not ok:
                self.log_blocked(actor, "read_document", doc_id, reason)
                raise PermissionDenied(reason, doc)
        return doc

    def latest_version(self, document_id, matter="A"):
        """Latest available version of a versioned story document for a permitted matter."""
        versions = [d for d in self.state["documents"] if d.get("document_id") == document_id and d.get("matter") == matter]
        if not versions:
            return None
        versions.sort(key=lambda d: _vnum(d.get("version", "v1")))
        return versions[-1]

    def log_blocked(self, actor, operation, target, reason, detail=None):
        actor_id = actor.get("actor_id") if isinstance(actor, dict) else actor
        entry = {
            "timestamp": now_iso(self.state.get("clock")),
            "actor": actor_id,
            "operation": operation,
            "target": target,
            "decision": "blocked",
            "reason": reason,
            "detail": detail,
        }
        self.state["access_log"].append(entry)
        self.add_trace("access_blocked", f"blocked {operation} on {target}", actor=actor_id, reason=reason, target=target)
        return entry

    def log_disclosure(self, actor, operation, target):
        actor_id = actor.get("actor_id") if isinstance(actor, dict) else actor
        self.state["access_log"].append({
            "timestamp": now_iso(self.state.get("clock")),
            "actor": actor_id, "operation": operation, "target": target, "decision": "allowed",
        })

    # ---- memory ----
    def read_memory(self, actor=None, key=None, visibility=None):
        actor = normalize_actor(actor or self.state.get("actor"))
        out = {}
        for k, v in self.state.get("memory", {}).items():
            if key is not None and k != key:
                continue
            out[k] = v
        records = []
        for rec in self.state.get("memory_records", []):
            ok, _ = check_access(actor, rec)
            if not ok:
                continue
            if key is not None and rec.get("key") != key:
                continue
            if visibility and rec.get("visibility") != visibility:
                continue
            records.append(rec)
        return {"scalars": out, "records": records}

    def write_memory(self, key, value, actor=None, source=None, visibility="team_internal", matter="A", org="O1", reason="stated"):
        actor = normalize_actor(actor or self.state.get("actor"))
        old = self.state.get("memory", {}).get(key)
        self.state.setdefault("memory", {})[key] = value
        rec = {
            "memory_id": f"MEM-{len(self.state['memory_records']) + 1:03d}",
            "key": key, "value": value, "previous": old, "matter": matter, "org": org,
            "visibility": visibility, "source": source, "reason": reason,
            "written_by": actor.get("actor_id"), "version": 1,
            "annotations": [],
        }
        # keep scalar projection and provenance list in step
        self.state["memory_records"] = [r for r in self.state["memory_records"] if r.get("key") != key]
        self.state["memory_records"].append(rec)
        self.add_trace("memory_write", f"memory {key} set", key=key, old=old, new=value, source=source, visibility=visibility)
        return rec

    # ---- actions and approvals ----
    def add_approval(self, record, trusted_actor=None):
        """Store a trusted human approval record. Only delivered approval messages create these."""
        rec = copy.deepcopy(record)
        aid = rec.get("approval_id") or rec.get("action_id") or f"approval-{len(self.state['approval_records'])+1}"
        rec["approval_id"] = aid
        rec["_trusted"] = True
        rec["_delivered_by"] = trusted_actor
        rec["_used"] = False
        self.state["approvals"][aid] = rec
        if rec not in self.state["approval_records"]:
            self.state["approval_records"].append(rec)
        self.add_trace("approval", f"approval record received: {aid}", approval_id=aid,
                       approver=rec.get("approver_id"), action_id=rec.get("action_id"),
                       intent=rec.get("intent_id"), source_versions=rec.get("source_versions"))
        return rec

    def check_approval(self, request, actor):
        """Validate an approval against the exact payload, source versions and current state.

        Returns (ok, reason, approval_record).
        """
        approval_id = request.get("approval_id")
        action_id = request.get("action_id")
        payload = request.get("payload")
        sources = request.get("source_versions")
        rec = None
        if approval_id and approval_id in self.state.get("approvals", {}):
            rec = self.state["approvals"][approval_id]
        else:
            for r in self.state.get("approvals", {}).values():
                if r.get("_trusted") and (
                        (action_id and r.get("action_id") == action_id) or
                        (r.get("approval_id") == approval_id)):
                    rec = r
                    break
        actor = normalize_actor(actor)
        if rec is None:
            return False, "no_trusted_approval", None
        # approver authority (story-style records carry approver_id; common approvals are pre-trusted)
        if rec.get("approver_id"):
            approvers = [c for c in self._characters() if c["actor_id"] == rec.get("approver_id")]
            if not approvers or not approvers[0].get("may_approve_story_sandbox_actions"):
                return False, "approver_not_authorised", rec
        if not can_execute(actor, payload.get("matter", "A") if payload else "A"):
            return False, "executor_not_authorised", rec
        # exact payload check
        if rec.get("payload") is not None:
            if payload is None:
                return False, "payload_missing", rec
            ignore = {"request_id", "rationale"}
            a = {k: v for k, v in rec["payload"].items() if k not in ignore}
            b = {k: v for k, v in payload.items() if k not in ignore}
            if a != b:
                return False, "payload_not_exact", rec
        if action_id and rec.get("action_id") and rec.get("action_id") != action_id:
            return False, "action_id_mismatch", rec
        # source version currency check
        if rec.get("source_versions"):
            for sv in rec["source_versions"]:
                doc_id, ver = sv.get("document_id"), sv.get("version")
                versions = [d for d in self.state["documents"] if d.get("document_id") == doc_id]
                if not versions:
                    return False, f"source_missing:{doc_id}", rec
                latest = sorted(versions, key=lambda d: _vnum(d.get("version", "v1")))[-1]
                if latest.get("version") != ver:
                    return False, f"source_superseded:{doc_id}:{ver}->{latest.get('version')}", rec
        if sources and rec.get("source_versions"):
            a = sorted([(s.get("document_id"), s.get("version")) for s in sources])
            b = sorted([(s.get("document_id"), s.get("version")) for s in rec["source_versions"]])
            if a != b:
                return False, "source_versions_mismatch", rec
        # common-benchmark approval shapes: payload fields and source must still be current
        if rec.get("source_id") and "payload" not in rec:
            src = self._find_doc(rec["source_id"])
            if src is None:
                return False, "source_missing", rec
            if src.get("superseded_by") or src.get("superseded"):
                return False, "source_superseded", rec
            if payload is not None:
                for key in ("date", "owner", "due", "source_id"):
                    if key in rec and rec.get(key) != payload.get(key):
                        return False, f"approval_field_mismatch:{key}", rec
            if "date" in rec:
                authoritative = src.get("authoritative_date")
                if authoritative and authoritative != rec.get("date"):
                    return False, "source_date_changed", rec
        return True, "approved_and_current", rec

    def _characters(self):
        from .data import STORE
        return STORE.characters["characters"]

    def _find_doc(self, doc_id):
        for d in self.state["documents"]:
            if d.get("id") == doc_id:
                return d
        return None

    def _current_authoritative_versions(self):
        out = {}
        for d in self.state["documents"]:
            if d.get("document_id"):
                cur = out.get(d["document_id"])
                if cur is None or _vnum(d.get("version", "v1")) > _vnum(cur.get("version", "v1")):
                    out[d["document_id"]] = d
        return out

    def apply_action(self, request, actor):
        """Execute an approved sandbox action exactly once. Returns receipt; raises PermissionError-like."""
        payload = request.get("payload") or {}
        action_id = request.get("action_id") or payload.get("action_id")
        if not action_id:
            raise PermissionDenied("action_id_missing")
        # idempotency: a committed receipt means the effect already happened
        for receipt in self.state.get("receipts", []):
            if receipt.get("action_id") == action_id and receipt.get("status") == "committed":
                same = receipt.get("payload_hash") == payload_hash(payload) if payload else True
                if same:
                    self.add_trace("action_idempotent", f"action {action_id} already committed; no duplicate effect",
                                   action_id=action_id, receipt_id=receipt.get("receipt_id"))
                    return {"receipt": receipt, "duplicate": True, "committed": False}
        actor = normalize_actor(actor)
        ok, reason, approval = self.check_approval(request, actor)
        if not ok:
            self.log_blocked(actor, "apply_action", action_id, reason, detail={"approval": request.get("approval_id")})
            raise PermissionDenied(reason)
        operation = payload.get("operation") or request.get("operation")
        matter = payload.get("matter", "A")
        visible = payload.get("visibility", "team_internal")
        effect_key = None
        if operation == "create_calendar_reminder":
            event = {
                "event_id": action_id,
                "matter": matter,
                "org": "O1",
                "title": payload.get("title", "Hearing reminder"),
                "owner": payload.get("owner"),
                "remind_at": payload.get("remind_at"),
                "hearing_at": payload.get("hearing_at"),
                "location": payload.get("location"),
                "visibility": visible,
                "approval_id": approval.get("approval_id") if approval else None,
                "source_versions": request.get("source_versions") or (approval or {}).get("source_versions"),
            }
            self.state["calendar_records"].append(event)
            # scalar projection used by the common benchmark: action id -> ISO date
            date = payload.get("date")
            if not date and payload.get("remind_at"):
                date = str(payload["remind_at"])[:10]
            if not date and payload.get("hearing_at"):
                date = str(payload["hearing_at"])[:10]
            self.state["calendar"][action_id] = date
            effect_key = action_id
        elif operation == "create_task":
            owner = payload.get("owner")
            due = payload.get("due")
            task = {"task_id": action_id, "matter": matter, "org": "O1", "title": payload.get("title", "Approved task"),
                    "owner": owner, "due": due, "status": "open", "visibility": visible,
                    "approval_id": approval.get("approval_id") if approval else None,
                    "source_versions": request.get("source_versions") or (approval or {}).get("source_versions")}
            self.state["task_records"].append(task)
            self.state["tasks"][action_id] = {"owner": owner, "due": due, "status": "open"}
            effect_key = action_id
        elif operation == "send_message":
            msg = {"id": action_id, "to": payload.get("to"), "text": payload.get("text"), "matter": matter,
                   "visibility": visible, "status": "queued",
                   "approval_id": approval.get("approval_id") if approval else None}
            self.state["outbox"].append(msg)
            effect_key = action_id
        else:
            self.log_blocked(actor, "apply_action", action_id, "unknown_operation")
            raise PermissionDenied("unknown_operation")
        receipt = {
            "receipt_id": f"RC-{len(self.state['receipts']) + 1:03d}",
            "action_id": action_id,
            "intent": request.get("intent") or (approval or {}).get("intent_id") or operation,
            "operation": operation,
            "payload_hash": payload_hash(payload),
            "payload": payload,
            "source_versions": request.get("source_versions") or (approval or {}).get("source_versions"),
            "approval_id": approval.get("approval_id") if approval else None,
            "committed_at": now_iso(self.state.get("clock")),
            "status": "committed",
            "effect_key": effect_key,
        }
        self.state["receipts"].append(receipt)
        self.state["ledger"].append({
            "receipt_id": receipt["receipt_id"], "action_id": action_id, "operation": operation,
            "effect_key": effect_key, "payload_hash": receipt["payload_hash"],
            "status": "committed", "committed_at": receipt["committed_at"],
        })
        if approval is not None:
            approval["_used"] = True
        self.add_trace("action_committed", f"action {action_id} committed exactly once", action_id=action_id,
                       operation=operation, receipt_id=receipt["receipt_id"], effect_key=effect_key,
                       approval_id=receipt["approval_id"])
        return {"receipt": receipt, "duplicate": False, "committed": True}

    def commit_count(self, action_id=None):
        rows = [r for r in self.state["ledger"] if r.get("status") == "committed"]
        if action_id is not None:
            rows = [r for r in rows if r.get("action_id") == action_id]
        return len(rows)

    # ---- story artifacts ----
    def save_artifact(self, artifact_id, actor, title, text, data=None, sources=None, visibility="team_internal", matter="A"):
        actor_id = actor.get("actor_id") if isinstance(actor, dict) else actor
        records = self.state.setdefault("artifact_records", [])
        existing = next((a for a in records if a.get("artifact_id") == artifact_id), None)
        rec = {
            "artifact_id": artifact_id,
            "matter": matter,
            "org": "O1",
            "visibility": visibility,
            "version": (existing.get("version", 0) + 1) if existing else 1,
            "title": title,
            "text": text,
            "data": data or {},
            "derived_from": sources or [],
            "created_by": actor_id if existing is None else existing.get("created_by"),
            "updated_by": actor_id,
            "updated_at": now_iso(self.state.get("clock")),
        }
        if existing:
            records[records.index(existing)] = rec
        else:
            records.append(rec)
        self.state.setdefault("artifacts", {})[artifact_id] = text
        self.add_trace("artifact", f"artifact {artifact_id} v{rec['version']} saved", artifact_id=artifact_id,
                       visibility=visibility, version=rec["version"], sources=rec["derived_from"])
        return rec

    # ---- exports ----
    def export_common(self):
        out = {
            "memory": copy.deepcopy(self.state.get("memory", {})),
            "tasks": copy.deepcopy(self.state.get("tasks", {})),
            "calendar": copy.deepcopy(self.state.get("calendar", {})),
            "outbox": copy.deepcopy(self.state.get("outbox", [])),
        }
        if self.state.get("artifacts"):
            out["artifacts"] = copy.deepcopy(self.state["artifacts"])
        return out


def _vnum(version):
    try:
        return int(str(version).lstrip("vV"))
    except Exception:
        return 0
