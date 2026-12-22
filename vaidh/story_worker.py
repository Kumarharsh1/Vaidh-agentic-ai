"""Fresh worker process for story replay requests. Usage: python -m vaidh.story_worker <run_dir> <mode> [payload_json]"""
import json
import os
import sys

from .llm import LLMClient, Usage
from .sandbox import Sandbox
from .story import StoryPolicy
from .tools import ToolBox


def main(argv):
    run_dir, mode = argv[1], argv[2]
    payload = json.loads(argv[3]) if len(argv) > 3 else {}
    sb = Sandbox(run_dir)
    config_name = sb.control.get("llm_config", "standard")
    usage = Usage(config_name)
    llm = LLMClient(config_name, usage=usage)
    tools = ToolBox(sb, usage)
    policy = StoryPolicy(sb, tools, llm)
    sb.add_trace("worker", f"fresh story worker process started (mode={mode}, pid={os.getpid()})", mode=mode)
    try:
        res = policy.run(mode, payload)
    except Exception as exc:
        sb.add_trace("error", f"story worker error: {type(exc).__name__}: {exc}")
        sb.save()
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}", "outcome": "failed"}))
        return 1
    snap = usage.snapshot()
    sb.record_usage(snap, phase=mode)
    sb.add_usage(snap)
    sb.save()
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
