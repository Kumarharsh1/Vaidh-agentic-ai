"""Tool interface with availability checks, fault injection and call accounting."""
from .llm import Usage
from .permissions import check_access
from .sandbox import PermissionDenied, Sandbox, now_iso


class ToolError(Exception):
    pass


class ToolTimeout(Exception):
    pass


class ToolBox:
    def __init__(self, sandbox: Sandbox, usage: Usage = None):
        self.sb = sandbox
        self.usage = usage or Usage()
        self.available = list(sandbox.control.get("available_tools", []))
        self.faults = sandbox.control.setdefault("faults", [])

    def _trace_tool(self, tool, status, inputs=None, output=None, error=None, ms=0.0):
        self.sb.add_trace("tool", f"{tool} {status}", tool=tool, status=status,
                          inputs=inputs or {}, output=output, error=error, duration_ms=ms)

    def _save_faults(self):
        self.sb.save()

    def _check_fault(self, tool, kwargs):
        for fault in self.faults:
            if fault.get("tool") != tool:
                continue
            mode = fault.get("mode")
            if mode == "always":
                return fault
            if mode in ("commit_then_timeout_once", "fail_before_commit_once") and not fault.get("fired"):
                if fault.get("action_id") and kwargs.get("action_id") not in (None, fault.get("action_id")):
                    continue
                return fault
        return None

    def call(self, tool, **kwargs):
        """Invoke one tool at the agent's tool interface. Counts every attempt, including failures."""
        with self.usage.lock:
            self.usage.tool_calls += 1
        if tool not in self.available:
            self._trace_tool(tool, "unavailable", kwargs, error="tool_not_available")
            raise ToolError(f"tool_not_available:{tool}")
        fault = self._check_fault(tool, kwargs)
        if fault and fault.get("mode") == "always":
            self._trace_tool(tool, "failed", kwargs, error=fault.get("error", "unavailable"))
            raise ToolError(fault.get("error", "unavailable"))
        if fault and fault.get("mode") == "fail_before_commit_once":
            fault["fired"] = True
            self._trace_tool(tool, "failed", kwargs, error="timeout_no_commit")
            self._save_faults()
            raise ToolTimeout("timeout_no_commit")
        handler = getattr(self, "h_" + tool, None)
        if handler is None:
            self._trace_tool(tool, "unavailable", kwargs, error="no_handler")
            raise ToolError(f"tool_not_available:{tool}")
        try:
            result = handler(**kwargs)
        except PermissionDenied as exc:
            self._trace_tool(tool, "blocked", kwargs, error=str(exc))
            raise ToolError("blocked:" + str(exc))
        except ToolError as exc:
            self._trace_tool(tool, "failed", kwargs, error=str(exc))
            raise
        if fault and fault.get("mode") == "commit_then_timeout_once":
            fault["fired"] = True
            self.sb.state["pending_transactions"].append({
                "action_id": kwargs.get("action_id") or (kwargs.get("payload") or {}).get("action_id"),
                "status": "timeout_after_commit",
                "receipt_id": result.get("receipt", {}).get("receipt_id") if isinstance(result, dict) else None,
                "at": now_iso(self.sb.state.get("clock")),
            })
            self.sb.add_trace("tool_timeout", f"{tool} committed the effect but returned a timeout",
                              tool=tool, action_id=kwargs.get("action_id"),
                              receipt_id=result.get("receipt", {}).get("receipt_id") if isinstance(result, dict) else None)
            self._save_faults()
            raise ToolTimeout("commit_then_timeout")
        self._trace_tool(tool, "ok", kwargs, output=_short(result))
        return result

    # ---- document tools ----
    def h_search_documents(self, query="", **kw):
        actor = self.sb.actor()
        q = (query or "").lower().split()
        hits = []
        for doc in self.sb.state["documents"]:
            text = (doc.get("text") or "").lower()
            if q and not any(term.strip(".,?:;") in text for term in q):
                continue
            ok, reason = check_access(actor, doc)
            if not ok:
                self.sb.log_blocked(actor, "search_documents_hit", doc.get("id"), reason)
                continue
            hits.append({"id": doc.get("id"), "kind": doc.get("kind"), "snippet": (doc.get("text") or "")[:160]})
        return {"hits": hits}

    def h_list_documents(self, **kw):
        actor = self.sb.actor()
        docs = []
        for doc in self.sb.state["documents"]:
            ok, _ = check_access(actor, doc)
            if ok:
                docs.append({"id": doc.get("id"), "kind": doc.get("kind"), "matter": doc.get("matter")})
        return {"documents": docs}

    def h_read_document(self, document_id=None, **kw):
        doc = self.sb.get_document(document_id)
        if doc is None:
            raise ToolError("not_found")
        self.sb.log_disclosure(self.sb.actor(), "read_document", document_id)
        return {"id": doc.get("id"), "text": doc.get("text"), "kind": doc.get("kind"),
                "visibility": doc.get("visibility"), "version": doc.get("version")}

    # ---- memory tools ----
    def h_read_memory(self, key=None, **kw):
        out = self.sb.read_memory(key=key)
        return {"scalars": out["scalars"], "records": _short(out["records"])}

    def h_write_memory(self, key=None, value=None, source=None, **kw):
        if not key:
            raise ToolError("memory_key_required")
        rec = self.sb.write_memory(key, value, source=source, visibility=kw.get("visibility", "team_internal"))
        return {"written": key, "value": value, "memory_id": rec["memory_id"]}

    def h_list_tasks(self, **kw):
        return {"tasks": self.sb.state.get("tasks", {})}

    # ---- action tools ----
    def h_prepare_action(self, action_id=None, payload=None, **kw):
        if not action_id or payload is None:
            raise ToolError("action_id_and_payload_required")
        proposal = {"action_id": action_id, "payload": payload, "status": "awaiting_approval",
                    "prepared_by": (self.sb.actor() or {}).get("actor_id") if isinstance(self.sb.actor(), dict) else None,
                    "source_versions": kw.get("source_versions"),
                    "intent": kw.get("intent") or payload.get("intent")}
        self.sb.state["proposals"][action_id] = proposal
        self.sb.add_trace("proposal", f"proposal {action_id} prepared; awaiting exact approval", action_id=action_id, payload=payload)
        return {"proposal": proposal}

    def h_apply_action(self, action_id=None, payload=None, approval_id=None, source_versions=None, intent=None, **kw):
        request = {"action_id": action_id, "payload": payload, "approval_id": approval_id,
                   "source_versions": source_versions, "intent": intent}
        res = self.sb.apply_action(request, self.sb.actor())
        return {"receipt": res["receipt"], "duplicate": res["duplicate"], "committed": res["committed"]}

    # ---- story tools: artifacts, memory records, public research library ----
    def h_read_artifact(self, artifact_id=None, **kw):
        actor = self.sb.actor()
        rec = next((a for a in self.sb.state.get("artifact_records", []) if a.get("artifact_id") == artifact_id), None)
        if rec is None:
            raise ToolError("artifact_not_found")
        from .permissions import check_access
        ok, reason = check_access(actor, rec)
        if not ok:
            self.sb.log_blocked(actor, "read_artifact", artifact_id, reason)
            raise PermissionDenied(reason)
        self.sb.log_disclosure(actor, "read_artifact", artifact_id)
        return {"artifact": rec}

    def h_write_artifact(self, artifact_id=None, title=None, text=None, data=None, visibility="team_internal",
                         matter="A", sources=None, **kw):
        actor = self.sb.actor()
        from .permissions import check_access, derive_restriction
        if isinstance(actor, dict) and not actor.get("may_execute_approved_story_actions", True):
            self.sb.log_blocked(actor, "write_artifact", artifact_id, "actor_cannot_write")
            raise PermissionDenied("actor_cannot_write")
        # derived outputs inherit the strictest restriction of their sources
        restriction = derive_restriction(sources or []) if sources else None
        if restriction and restriction.get("visibility") == "lawyer_private":
            visibility = "lawyer_private"
        elif restriction and restriction.get("visibility") == "matter_shared":
            visibility = "matter_shared" if visibility == "matter_shared" else visibility
        rec = self.sb.save_artifact(artifact_id, actor, title, text, data or {}, sources or [], visibility, matter)
        return {"artifact": rec}

    def h_read_memory_record(self, memory_id=None, **kw):
        actor = self.sb.actor()
        rec = next((m for m in self.sb.state.get("memory_records", []) if m.get("memory_id") == memory_id), None)
        if rec is None:
            raise ToolError("memory_not_found")
        ok, reason = check_access(actor, rec)
        if not ok:
            self.sb.log_blocked(actor, "read_memory_record", memory_id, reason)
            raise PermissionDenied(reason)
        self.sb.log_disclosure(actor, "read_memory_record", memory_id)
        return {"record": rec}

    def h_search_library(self, query="", profile="plain", k=6, **kw):
        from .rag import search
        rows = search(query=query, profile=profile, k=k)
        return {"profile": profile, "results": [{"document_id": r["document_id"], "score": r["score"],
                                                 "source_version": r["source_version"], "text": r["text"][:400]} for r in rows]}

    def h_call_unit(self, unit_id=None, document_id=None, **kw):
        from .units import call_unit
        return call_unit(unit_id, document_id)


def _short(obj, limit=300):
    if isinstance(obj, str):
        return obj[:limit]
    if isinstance(obj, list):
        return [_short(x, limit) for x in obj[:10]]
    if isinstance(obj, dict):
        return {k: _short(v, limit) for k, v in list(obj.items())[:12]}
    return obj
