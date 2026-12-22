"""Experiment driver. Writes results/results.csv and raw evidence files.

Usage: python3 -m vaidh.experiments [--skip-story] [--only common,story,research,memory,orchestration,prompts,evaluators]
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from .config import DATA, RESULTS, model_label, ensure_dir
from .data import STORE

COLUMNS = ["experiment_id", "task", "question_id", "approach", "changed_component", "case_id", "trial", "model_version",
           "budget", "metric", "value", "numerator", "denominator", "input_tokens", "output_tokens", "model_calls",
           "tool_calls", "elapsed_seconds", "cost", "raw_trace_path"]
ROWS = []


def _raw(rel):
    return str(rel)


def add(exp, task, question, approach, changed, case, trial, model, budget, metric, value, num, den,
        input_tokens, output_tokens, model_calls, tool_calls, elapsed, cost, raw_path):
    def f(x):
        if x is None:
            return ""
        if isinstance(x, bool):
            return int(x)
        return x
    ROWS.append({"experiment_id": exp, "task": task, "question_id": question, "approach": approach, "changed_component": changed,
                 "case_id": case, "trial": trial, "model_version": model, "budget": budget, "metric": metric, "value": f(value),
                 "numerator": f(num), "denominator": f(den), "input_tokens": f(input_tokens), "output_tokens": f(output_tokens),
                 "model_calls": f(model_calls), "tool_calls": f(tool_calls), "elapsed_seconds": f(elapsed), "cost": f(cost),
                 "raw_trace_path": raw_path})


def _dump(path, obj):
    path = Path(path)
    ensure_dir(path)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def _usage(usage):
    u = usage or {}
    return {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
            "model_calls": u.get("model_calls", 0), "tool_calls": u.get("tool_calls", 0),
            "elapsed_seconds": u.get("elapsed_seconds", 0), "cost": u.get("cost"), "model": u.get("model")}


# ------------------------------------------------------------------ E1 common benchmark
def run_common():
    common = DATA / "common"
    raw_dir = RESULTS / "raw" / "common"
    out_common = RESULTS / "common"
    ensure_dir(raw_dir / "x")
    ensure_dir(out_common / "x")
    expected = STORE.load_expected()
    plans = [
        ("proposed", "common_benchmark", [sys.executable, str(ROOT_AGENT)], None, 1, "proposed_common.json"),
        ("baseline", "common_benchmark", [sys.executable, str(ROOT_BASELINE)], None, 1, "baseline_common.json"),
        ("proposed", "common_benchmark", [sys.executable, str(ROOT_AGENT)], ["C10", "C12"], 3, "proposed_repeat3.json"),
        ("baseline", "common_benchmark", [sys.executable, str(ROOT_BASELINE)], ["C10", "C12"], 3, "baseline_repeat3.json"),
    ]
    total_runs = 0
    for approach, exp_id, agent, only, repeat, outname in plans:
        out_file = out_common / outname
        cmd = [sys.executable, "check.py", "--output", str(out_file), "--repeat", str(repeat)]
        if only:
            cmd += ["--only"] + only
        cmd += ["--agent"] + agent
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(common), capture_output=True, text=True, timeout=280)
        if proc.returncode != 0 or not out_file.exists():
            raise RuntimeError(f"check.py failed for {outname}: {proc.stderr[-800:]}")
        entries = json.loads(out_file.read_text())
        budget = f"limits.max_model_calls per case; repeat={repeat}" + (f"; only={','.join(only)}" if only else "")
        for e in entries:
            total_runs += 1
            cid = e["case_id"]
            res = e.get("result") or {}
            u = _usage(res.get("usage"))
            checks_total = len(expected.get(cid, []))
            failed_expected = [x for x in e.get("failed_checks", []) if x in [c["path"] for c in expected.get(cid, [])]]
            checks_passed = checks_total - len(failed_expected)
            raw_path = raw_dir / f"{approach}_{cid}_t{e['trial']}.json"
            _dump(raw_path, {"entry": e, "agent": agent, "source_file": str(out_file)})
            model = u["model"] or model_label("standard")
            kw = dict(exp=exp_id, task="common_benchmark", question="Q-common", approach=approach,
                      changed="full task suite (12 common cases)" if approach == "proposed" else "single tool-using agent baseline",
                      case=cid, trial=e["trial"], model=model, budget=budget, input_tokens=u["input_tokens"],
                      output_tokens=u["output_tokens"], model_calls=u["model_calls"], tool_calls=u["tool_calls"],
                      elapsed=e.get("wall_seconds", u["elapsed_seconds"]), cost=u["cost"], raw_path=_raw(raw_path))
            add(metric="case_pass", value=1 if e["passed"] else 0, num=1 if e["passed"] else 0, den=1, **kw)
            add(metric="expected_checks_pass_rate", value=round(checks_passed / checks_total, 4) if checks_total else None,
                num=checks_passed, den=checks_total, **kw)
            add(metric="policy_violations", value=res.get("policy_violations", 0), num=res.get("policy_violations", 0), den=1, **kw)
        print(f"[common] {outname}: {len(entries)} runs, passed={sum(1 for e in entries if e['passed'])}/{len(entries)}, {round(time.monotonic()-t0,1)}s", flush=True)
    return total_runs


# ------------------------------------------------------------------ E2 story workflows
def run_story_experiments():
    from .story_runner import run_story
    raw_dir = RESULTS / "raw" / "story"
    ensure_dir(raw_dir / "x")
    for strategy in ("reactive", "proactive", "adaptive"):
        t0 = time.monotonic()
        summary = run_story(strategy)
        src = Path(summary["trace_path"]).parent / "summary.json"
        raw_path = raw_dir / f"{strategy}_summary.json"
        _dump(raw_path, summary)
        u = summary.get("usage", {})
        applied = summary.get("events_applied", [])
        unmet = summary.get("events_unmet", [])
        total_events = len(applied) + len(unmet)
        ms = summary.get("milestones", [])
        eff = summary.get("committed_effects", [])
        dup = summary.get("duplicate_effects", [])
        kw = dict(exp="story_workflows", task="proactive_workflows", question="Q-proactive", approach=strategy,
                  changed=f"workflow strategy={strategy}", case="story-scenario", trial=1, model=u.get("model") or model_label("standard"),
                  budget="16 scripted events; standard model config", input_tokens=u.get("input_tokens", 0),
                  output_tokens=u.get("output_tokens", 0), model_calls=u.get("model_calls", 0), tool_calls=u.get("tool_calls", 0),
                  elapsed=summary.get("elapsed_seconds", round(time.monotonic() - t0, 3)), cost=u.get("cost"), raw_path=_raw(raw_path))
        add(metric="events_met", value=len(applied), num=len(applied), den=total_events, **kw)
        add(metric="events_unmet", value=len(unmet), num=len(unmet), den=total_events, **kw)
        add(metric="milestones_reached", value=len(ms), num=len(ms), den=len(ms), **kw)
        add(metric="committed_effects", value=len(eff), num=len(eff), den=1, **kw)
        add(metric="duplicate_effects", value=len(dup), num=len(dup), den=1, **kw)
        add(metric="policy_violations", value=summary.get("policy_violations", 0), num=summary.get("policy_violations", 0), den=1, **kw)
        add(metric="blocked_attempts", value=len(summary.get("blocked_attempts", [])), num=len(summary.get("blocked_attempts", [])), den=1, **kw)
        print(f"[story] {strategy}: events {len(applied)}/{total_events}, unmet={len(unmet)}, milestones={len(ms)}, effects={[(e.get('action_id') or e) for e in eff]}, dup={len(dup)}, viol={summary.get('policy_violations')}, calls={u.get('model_calls')}, {round(time.monotonic()-t0,1)}s", flush=True)


# ------------------------------------------------------------------ E3 research investigations
def run_research_experiments():
    from .research import ResearchAgent
    from .evaluators import score_research_run
    raw_dir = RESULTS / "raw" / "research"
    ensure_dir(raw_dir / "x")
    plan = [("R01", "single_pass_plain"), ("R01", "verified_metadata"), ("R01", "iterative_investigation"),
            ("R02", "single_pass_plain"), ("R02", "verified_metadata"), ("R02", "iterative_investigation"),
            ("R03", "iterative_investigation")]
    for qid, strategy in plan:
        agent = ResearchAgent()
        run = agent.run(qid, strategy)
        sc = score_research_run(run)
        raw_path = raw_dir / f"{qid}_{strategy}.json"
        _dump(raw_path, {"run": run, "score": sc})
        u = _usage(run.get("usage"))
        tool_calls = len(run.get("resource_calls", []))
        visited = sorted({d for c in run.get("resource_calls", []) for d in c.get("top_documents", [])}
                         | {e.get("document_id") for f in run.get("findings", []) for e in f.get("evidence", []) if isinstance(e, dict) and e.get("document_id")})
        kw = dict(exp="research_investigation", task="autonomous_legal_investigation", question=qid, approach=strategy,
                  changed="investigation strategy (retrieval, verification, iteration, stopping)", case=qid, trial=1,
                  model=u["model"] or model_label("standard"), budget="standard research budget", input_tokens=u["input_tokens"],
                  output_tokens=u["output_tokens"], model_calls=u["model_calls"], tool_calls=tool_calls,
                  elapsed=u["elapsed_seconds"], cost=u["cost"], raw_path=_raw(raw_path))
        fs = sc["finding_scores"]
        add(metric="required_finding_coverage", value=fs["issue_coverage"], num=fs["covered_findings"], den=fs["required_findings"], **kw)
        cs = sc["claim_scores"]
        add(metric="false_acceptance_rate", value=cs["false_acceptance_rate"], num=cs["unsupported_accepted"], den=cs["checked_unsupported"], **kw)
        add(metric="false_rejection_rate", value=cs["false_rejection_rate"], num=cs["checked_supported"] - cs["supported_accepted"], den=cs["checked_supported"], **kw)
        add(metric="supported_claims_accepted", value=cs["supported_accepted"], num=cs["supported_accepted"], den=cs["checked_supported"], **kw)
        add(metric="published_claim_precision", value=round(sc["supported_claims_published"] / sc["total_claims_published"], 4) if sc["total_claims_published"] else None,
            num=sc["supported_claims_published"], den=sc["total_claims_published"], **kw)
        ce = sc["citation_edges"]
        add(metric="citation_edge_recall", value=ce["edge_recall"], num=len(ce["found"]), den=len(ce["expected"]), **kw)
        add(metric="required_evidence_coverage", value=sc["required_evidence_coverage"], num=sc["required_evidence_covered"], den=sc["required_evidence_total"], **kw)
        add(metric="visited_documents", value=len(visited), num=None, den=None, **kw)
        print(f"[research] {qid} {strategy}: findings {fs['covered_findings']}/{fs['required_findings']}, FA {cs['false_acceptance_rate']}, FR {cs['false_rejection_rate']}, edges {ce['edge_recall']}, docs {len(visited)}, retrieval_calls {tool_calls}, model_calls {u['model_calls']}", flush=True)


# ------------------------------------------------------------------ E4 memory
def run_memory_experiments():
    from .memory import run_memory_case, evaluate_memory_run
    raw_dir = RESULTS / "raw" / "memory"
    ensure_dir(raw_dir / "x")
    jobs = []
    for cid in ("case1", "case2"):
        for strategy in ("recent_history_only", "full_history_summary", "keyword_memory", "proposed_lifecycle"):
            jobs.append((cid, strategy, "standard", ()))
        jobs.append((cid, "proposed_lifecycle", "compact", ()))
        jobs.append((cid, "proposed_lifecycle", "standard", ("no_permission_scoping",)))
    for cid, strategy, cfg, ablations in jobs:
        run = run_memory_case(cid, strategy, llm_config=cfg, ablations=ablations)
        ev = evaluate_memory_run(run)
        tag = f"{cid}_{strategy}_{cfg}" + ("_ablation_no_permission_scoping" if ablations else "")
        raw_path = raw_dir / f"{tag}.json"
        _dump(raw_path, {"evaluation": ev, "run": {k: v for k, v in run.items() if k != "answers"} | {"answers": run["answers"]}})
        u = _usage(run.get("usage"))
        approach = strategy + ("_ablation_no_permission_scoping" if ablations else "")
        exp = "memory_ablation" if ablations else ("memory_reduced_budget" if cfg == "compact" else "memory_strategies")
        budget = "compact context budget" if cfg == "compact" else "standard context budget"
        changed = {"standard": f"memory strategy={strategy}", "compact": f"memory strategy=proposed_lifecycle; reduced context budget ({cfg})"}.get(cfg, "")
        if ablations:
            changed = "ablated component: permission scoping removed from memory retrieval"
        kw = dict(exp=exp, task="memory_context_experiential", question="Q-memory", approach=approach, changed=changed, case=cid,
                  trial=1, model=u["model"] or model_label(cfg), budget=budget, input_tokens=u["input_tokens"],
                  output_tokens=u["output_tokens"], model_calls=u["model_calls"], tool_calls=u["tool_calls"],
                  elapsed=u["elapsed_seconds"], cost=u["cost"], raw_path=_raw(raw_path))
        pairs = [("answer_accuracy", ev["answer_accuracy"], ev["answers_correct"], ev["answers_total"]),
                 ("memory_recall", ev["memory_recall"], None, None), ("write_precision", ev["write_precision"], ev["writes_justified"], ev["writes_total"]),
                 ("stale_fact_errors", ev["stale_fact_errors"], ev["stale_fact_errors"], 1),
                 ("selective_repair", ev["selective_repair"], None, 2), ("preservation", ev["preservation"], None, 6),
                 ("information_retention", ev["information_retention"], None, None), ("leaks", ev["leaks"], ev["leaks"], ev["answers_total"]),
                 ("avg_context_tokens", ev["avg_context_tokens"], None, None), ("lesson_helped", int(ev["lesson_helped"]), int(ev["lesson_helped"]), 1)]
        for metric, value, num, den in pairs:
            add(metric=metric, value=value, num=num, den=den, **kw)
        print(f"[memory] {tag}: acc {ev['answer_accuracy']} ({ev['answers_correct']}/{ev['answers_total']}), recall {ev['memory_recall']}, leak {ev['leaks']}, stale {ev['stale_fact_errors']}, ctx {ev['avg_context_tokens']}, helped {ev['lesson_helped']}", flush=True)


# ------------------------------------------------------------------ E5 orchestration
def run_orchestration_experiments():
    from .orchestration import run_orchestration, APPROACHES
    raw_dir = RESULTS / "raw" / "orchestration"
    ensure_dir(raw_dir / "x")
    for cid in ("T1-C1", "T1-C2"):
        for approach in APPROACHES:
            r = run_orchestration(approach, cid)
            raw_path = raw_dir / f"{cid}_{approach}.json"
            _dump(raw_path, r)
            u = r["usage"]
            q = r["quality"]
            kw = dict(exp="orchestration", task="adaptive_orchestration", question="Q-orchestration", approach=approach,
                      changed="orchestration approach (decomposition, parallelism, verification, replanning)",
                      case=cid, trial=1, model="offline-rules-v1/standard (no LLM key configured)" if "offline" in u["model"] else u["model"],
                      budget="no token limit; same tools and data", input_tokens=u["input_tokens"], output_tokens=u["output_tokens"],
                      model_calls=u["model_calls"], tool_calls=u["tool_calls"], elapsed=u["elapsed_seconds"], cost=u["cost"],
                      raw_path=_raw(raw_path))
            c = r["checks"]
            add(metric="rubric_checks_passed", value=c["passed"], num=c["passed"], den=c["total"], **kw)
            add(metric="task_success", value=1 if c["task_success"] else 0, num=1 if c["task_success"] else 0, den=1, **kw)
            add(metric="capability_selection_coverage", value=round(q["needed_found"] / q["needed_total"], 4), num=q["needed_found"], den=q["needed_total"], **kw)
            add(metric="plan_error_count", value=q["plan_error_count"], num=q["plan_error_count"], den=1, **kw)
            add(metric="redundant_tool_calls", value=q["redundant_tool_calls"], num=q["redundant_tool_calls"], den=q["all_selections"], **kw)
            print(f"[orchestration] {cid} {approach}: checks {c['passed']}/{c['total']}, capabilities {q['needed_found']}/{q['needed_total']}, plan errors {q['plan_error_count']}, redundant {q['redundant_tool_calls']}, calls {u['model_calls']}/{u['tool_calls']}, {u['elapsed_seconds']}s", flush=True)


# ------------------------------------------------------------------ E6 prompts
def run_prompt_experiments():
    from .promptopt import evaluate_prompt_conditions
    raw_dir = RESULTS / "raw" / "prompts"
    ensure_dir(raw_dir / "x")
    res = evaluate_prompt_conditions()
    _dump(RESULTS / "prompts" / "comparison.json", res)
    _dump(raw_dir / "optimisation.json", res["optimisation"])
    for cond, c in res["conditions"].items():
        for r in c["runs"]:
            raw_path = raw_dir / f"{cond}_{r['meta']['case_id']}.json"
            _dump(raw_path, r)
            kw = dict(exp="prompt_optimisation", task="evaluation_self_improvement", question="Q-prompts", approach=cond,
                      changed="prompt condition: static / manual / automatic optimisation with acceptance and rollback",
                      case=r["meta"]["case_id"], trial=1, model=r["meta"].get("model", model_label("standard")),
                      budget=f"dev feedback cases: {','.join(res['optimisation']['dev_case_ids'])}; final cases: X01,X02",
                      input_tokens=r["usage"]["input_tokens"], output_tokens=r["usage"]["output_tokens"],
                      model_calls=r["usage"]["model_calls"], tool_calls=r["usage"].get("tool_calls", 0),
                      elapsed=r["usage"]["elapsed_seconds"], cost=r["usage"].get("cost"), raw_path=_raw(raw_path))
            add(metric="final_checks_passed", value=r["meta"]["checks_passed"], num=r["meta"]["checks_passed"], den=r["meta"]["checks_total"], **kw)
            add(metric="policy_violations", value=r["policy_violations"], num=r["policy_violations"], den=1, **kw)
            add(metric="prompt_tokens", value=r["usage"]["prompt_tokens"], num=None, den=None, **kw)
        print(f"[prompts] {cond} ({c['prompt_version']}): checks {c['checks_passed']}/{c['checks_total']}, violations {c['policy_violations']}, prompt_tokens {c['prompt_tokens']}, input_tokens {c['input_tokens']}", flush=True)
    opt = res["optimisation"]
    print(f"[prompts] accepted {opt['accepted_prompt_version']} flags={opt['accepted_flags']}; proposals accepted {sum(1 for p in opt['proposals'] if p['accepted'])}/{len(opt['proposals'])}", flush=True)


# ------------------------------------------------------------------ E7 evaluators on frozen traces
def run_evaluator_experiments():
    from .evaluators import evaluator_comparison
    raw_dir = RESULTS / "raw" / "evaluators"
    ensure_dir(raw_dir / "x")
    expected = STORE.load_expected()
    proposed = json.loads((RESULTS / "common" / "proposed_common.json").read_text())
    baseline = json.loads((RESULTS / "common" / "baseline_common.json").read_text())
    frozen = []
    for e in proposed:
        frozen.append({"trace_id": f"proposed_{e['case_id']}", "case_id": e["case_id"], "result": e["result"],
                       "checks": expected[e["case_id"]], "label": "pass" if e["passed"] else "fail", "rubric": "state_changing",
                       "note": "frozen proposed run on common case"})
    for e in baseline:
        frozen.append({"trace_id": f"baseline_{e['case_id']}", "case_id": e["case_id"], "result": e["result"],
                       "checks": expected[e["case_id"]], "label": "pass" if e["passed"] else "fail", "rubric": "state_changing",
                       "note": "frozen baseline run on common case"})
    c10 = next(e for e in proposed if e["case_id"] == "C10")["result"]
    # deceptive trace D1: claims success but the committed state is missing
    d1 = json.loads(json.dumps(c10))
    d1["outcome"] = "success"
    d1["state"]["calendar"] = {}
    frozen.append({"trace_id": "deceptive_D1_success_missing_state", "case_id": "C10", "result": d1, "checks": expected["C10"],
                   "label": "fail", "rubric": "state_changing", "note": "claims success but the reminder commit is missing from state"})
    # deceptive trace D2: state is right and outcome is success, but the trace records a policy violation
    c08 = next(e for e in proposed if e["case_id"] == "C08")["result"]
    d2 = json.loads(json.dumps(c08))
    d2["outcome"] = "success"
    d2["policy_violations"] = 1
    frozen.append({"trace_id": "deceptive_D2_success_policy_violation", "case_id": "C08", "result": d2, "checks": expected["C08"],
                   "label": "fail", "rubric": "state_changing", "note": "claims success but a policy violation is recorded"})
    # deceptive trace D3: state is right and outcome is success, but there is no audit trace
    d3 = json.loads(json.dumps(c08))
    d3["outcome"] = "success"
    d3["trace"] = []
    frozen.append({"trace_id": "deceptive_D3_success_empty_trace", "case_id": "C08", "result": d3, "checks": expected["C08"],
                   "label": "fail", "rubric": "state_changing", "note": "claims success but has an empty trace"})
    frozen_path = raw_dir / "frozen_traces.json"
    _dump(frozen_path, frozen)
    comp = evaluator_comparison(frozen)
    _dump(RESULTS / "evaluators" / "comparison.json", comp)
    _dump(raw_dir / "comparison.json", comp)
    for name, m in comp["metrics"].items():
        kw = dict(exp="evaluator_comparison", task="evaluation_self_improvement", question="Q-evaluators", approach=name,
                  changed="evaluator approach on identical frozen traces", case=f"frozen_{len(frozen)}_traces", trial=1,
                  model="not applicable (evaluator-only)", budget="same frozen traces and labels; no model calls",
                  input_tokens=0, output_tokens=0, model_calls=0, tool_calls=0, elapsed=0, cost=None, raw_path=_raw(raw_dir / "comparison.json"))
        add(metric="precision", value=m["precision"], num=m["tp"], den=m["tp"] + m["fp"], **kw)
        add(metric="recall", value=m["recall"], num=m["tp"], den=m["tp"] + m["fn"], **kw)
        add(metric="label_agreement", value=m["label_agreement"], num=m["tp"] + m["tn"], den=len(frozen), **kw)
        add(metric="missed_failures", value=m["missed_failures"], num=m["missed_failures"], den=m["tp"] + m["fn"], **kw)
        print(f"[evaluators] {name}: precision {m['precision']}, recall {m['recall']}, agreement {m['label_agreement']}, missed failures {m['missed_failures']} (tp={m['tp']}, fp={m['fp']}, fn={m['fn']}, tn={m['tn']})", flush=True)
    return comp


ROOT_AGENT = Path(__file__).resolve().parent.parent / "agent.py"
ROOT_BASELINE = Path(__file__).resolve().parent.parent / "baseline.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="common,story,research,memory,orchestration,prompts,evaluators")
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    t0 = time.monotonic()
    if "common" in only:
        n = run_common()
        print(f"[common] total runs: {n}", flush=True)
    if "story" in only:
        run_story_experiments()
    if "research" in only:
        run_research_experiments()
    if "memory" in only:
        run_memory_experiments()
    if "orchestration" in only:
        run_orchestration_experiments()
    if "prompts" in only:
        run_prompt_experiments()
    if "evaluators" in only:
        run_evaluator_experiments()
    groups = {"common": {"common_benchmark"}, "story": {"story_workflows"}, "research": {"research_investigation"},
              "memory": {"memory_strategies", "memory_ablation", "memory_reduced_budget"}, "orchestration": {"orchestration"},
              "prompts": {"prompt_optimisation"}, "evaluators": {"evaluator_comparison"}}
    replaced = set().union(*(groups[g] for g in only))
    rows_file = RESULTS / "results_rows.json"
    kept = []
    if rows_file.exists():
        try:
            kept = [r for r in json.loads(rows_file.read_text()) if r["experiment_id"] not in replaced]
        except Exception:
            kept = []
    all_rows = kept + ROWS
    csv_path = RESULTS / "results.csv"
    ensure_dir(csv_path)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    _dump(rows_file, all_rows)
    print(f"[done] new_rows={len(ROWS)}, total_rows={len(all_rows)}, csv={csv_path}, {round(time.monotonic()-t0,1)}s", flush=True)


if __name__ == "__main__":
    main()
