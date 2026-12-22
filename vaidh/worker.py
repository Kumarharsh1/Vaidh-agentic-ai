"""Worker process for common benchmark cases (also used for real restart tests).

Usage: python -m vaidh.worker <run_dir> <mode> [payload_json]
Each invocation is a fresh process that loads state from disk only.
"""
import json
import sys

from .common_policy import make_policy
from .llm import LLMClient, Usage
from .sandbox import Sandbox
from .tools import ToolBox


def main(argv):
    run_dir, mode = argv[1], argv[2]
    payload = json.loads(argv[3]) if len(argv) > 3 else {}
    sb = Sandbox(run_dir)
    config_name = sb.control.get("llm_config", "standard")
    usage = Usage(config_name)
    llm = LLMClient(config_name, usage=usage)
    tools = ToolBox(sb, usage)
    policy = make_policy(sb.control.get("system", "proposed"), sb, tools, llm)
    sb.add_trace("worker", f"fresh worker process started (mode={mode}, pid={__import__('os').getpid()})", mode=mode)
    try:
        res = policy.run(mode, payload)
    except Exception as exc:  # report to stderr, keep state consistent
        sb.add_trace("error", f"worker error: {type(exc).__name__}: {exc}")
        sb.save()
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}", "outcome": "failed",
                          "facts": {}, "evidence_ids": [], "rejected_evidence_ids": []}))
        return 1
    snap = usage.snapshot()
    sb.record_usage(snap, phase=mode)
    sb.add_usage(snap)
    sb.save()
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
