# VAIDH Legal Workbench

![Cartoon of the payment dispute and the robot assistant](docs/hero.svg)

**An AI assistant prototype for a small legal team.** Built for the IIT Kanpur Exploration Lab Agentic AI internship assignment. All people, companies and case documents in the story are fictional.

**Live demo:** https://vaidh-legal-workbench.onrender.com/ (free hosting, so the first load can be slow)

## The problem, in plain words

Aster billed Horizon ₹4,80,000. Aster says only ₹80,000 arrived. Horizon says it paid in full. Aster's lawyers must compare both accounts, find missing evidence, read court judgments, keep track of dates and keep private notes private.

## How it works

![Animated diagram of the six steps](docs/how-it-works.svg)

## Who is in the story

| | Person | Role | What they can see |
|---|---|---|---|
| 👩‍⚖️ | Nisha | Lead lawyer, the only approver | All of Aster's matter |
| 🔎 | Arjun | Researcher | Shared and team notes |
| 🧾 | Meera | Client | Shared records only |
| 🧐 | Kavya | Review lawyer | All of Aster's matter |
| 📅 | Dev | Coordinator | Shared and team notes |
| 🚧 | Farah | Lawyer on another case | Nothing of Aster's |

## What you can try

| Tab | What it shows |
|---|---|
| Matter & workflows | The story playing out: new documents, a changed hearing date, approvals, a timeout |
| Court research | A legal question, findings and the passages behind them |
| Units & library search | Search over 230 public judgments |
| Common benchmark | 12 supplied test cases |
| Results dashboard | Saved comparisons between strategies |

## Current status

- The recorded results come from **offline rule-based handlers, not a real LLM**.
- Several research findings, claim labels and memory facts are **written directly in the code**. So the results do not show that the system can reason about a new case.
- **Reused work:** the case data, court library and benchmark were supplied with the assignment. AI coding tools were used to help build this project.

---

# Technical details

One configurable prototype for the IIT Kanpur individual assignment (roll number 230). It covers all five tasks in one legal-team application for a fictional matter (Aster Components v Horizon Assemblies) and uses the supplied public court library (230 judgments, 8 supplied units).

> **Important honesty note — model backend.** No LLM API key or GPU was available in this workspace. The code has a real pluggable `LLMClient` (OpenAI-compatible, Groq, OpenRouter, Gemini, Ollama) but every reasoning call in the recorded results was served by **registered deterministic offline handlers** (`vaidh/llm.py`, label `offline-rules-v1/... (no LLM key configured)`). Token, call and cost fields are measured at the LLM interface, but the reasoning itself is rule-based, not a neural model. Results show what the harness, tools, permissions and policies do; they do not measure LLM reasoning quality. Configure a real provider (below) and rerun the same commands to get LLM-backed numbers.

## Agent architecture

```mermaid
flowchart LR
  U[User or UI] --> A[Agent]
  A --> P[Permissions check\nmatter + visibility]
  P --> T[Tools]
  T --> S[Sandbox state\ntasks, receipts, ledger]
  T --> R[Court library\n230 judgments]
  T --> M[Memory store\nfacts, lessons, permissions]
  A --> L[LLM client\nOpenAI, Groq, Gemini, Ollama or offline]
  L --> A
  A --> E[Evaluators]
  A --> O[Answer + audit trace]
```

The workflow story runs like this:

```mermaid
sequenceDiagram
  participant N as Court notice
  participant A as Agent
  participant W as Worker
  participant S as Sandbox
  N->>A: hearing notice v1, then v2
  A->>W: create reminder
  W->>S: write task + receipt
  A->>A: detect superseded notice
  A->>W: block stale reminder
  W->>S: record blocked attempt
  A->>W: create updated reminder
  W->>S: commit one effect (RC-001)
```

## Quick start

```bash
# Python 3.12, standard library only (numpy optional)
python3 -m pip install -r requirements.txt

# UI on port 3000
python3 app.py
# open http://localhost:3000

# Common benchmark adapter (from the common directory)
cd VAIDH_Agentic_AI_Data_230/common
python3 check.py --output /tmp/proposed.json --agent python3 ../../agent.py
python3 check.py --output /tmp/baseline.json --agent python3 ../../baseline.py
python3 check.py --only C10 C12 --repeat 3 --output ../../results/proposed3.json --agent python3 ../../agent.py

# Experiments (writes results/results.csv, results/results_rows.json, results/raw/**, ~3 min)
cd ../.. && python3 -m vaidh.experiments
python3 -m vaidh.experiments --only story      # one group only; merges into the CSV
```

## Model configuration

Set these environment variables (see `.env.example`): `VAIDH_LLM_PROVIDER` (`auto|openai|groq|openrouter|gemini|ollama|offline`), `OPENAI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` / `GEMINI_API_KEY` / `OLLAMA_HOST`, optional `VAIDH_MODEL`, and optional `VAIDH_COST_INPUT_PER_M` / `VAIDH_COST_OUTPUT_PER_M` for cost reporting. Gemini uses `GEMINI_API_KEY`, not `GOOGLE_API_KEY`. With no key, the offline handlers are used and the model label says so. If a network call fails, the client records the failure and falls back to the offline handler (`offline_fallbacks` in usage); the label still reports the configured provider, so check that counter before trusting a real-LLM run.

## What is in the repository

| Path | Purpose |
|---|---|
| `agent.py`, `baseline.py` | Common CLI adapters: proposed and single tool-using agent baseline. Both use the same `vaidh` codebase. |
| `app.py`, `ui/index.html` | Web UI (standard-library HTTP server, port 3000): matter workflows, court research, units/library search, common benchmark runner, results dashboard. |
| `vaidh/llm.py`, `config.py` | Pluggable LLM client, offline handler registry, token/cost accounting, provider resolution. |
| `vaidh/data.py` | Lazy data loader for story, common cases, court library, units. `load_expected()` / `load_reference_evidence()` are evaluator-only and are never called by the agent, tools, memory or prompt optimiser. |
| `vaidh/permissions.py` | Trusted actor context; matter AND visibility checks; approval and execution rules. Document text never grants access. |
| `vaidh/sandbox.py`, `tools.py` | Persisted sandbox state/control, audit trace, access log, approval validation, idempotent receipts and ledger, fault injection. |
| `vaidh/common_agent.py`, `common_policy.py`, `worker.py` | Common benchmark agent: plan → worker process per phase (real subprocess restart), budget enforcement, reconcile after timeout, scope limit, injection resistance. |
| `vaidh/story.py`, `story_worker.py`, `story_runner.py` | 16-event matter story (14 applied, 2 intercept points) run in reactive, proactive or adaptive mode with subprocess workers, windows, intercepts, recovery and duplicate delivery. |
| `vaidh/rag.py`, `units.py` | Retrieval over public fragments with two supplied profiles (`plain`, `metadata`); read-only supplied unit calls with source-version checks. Uses saved query vectors via numpy when available, else lexical matching. |
| `vaidh/research.py`, `evaluators.py` | Autonomous investigation (`single_pass_plain`, `verified_metadata`, `iterative_investigation`) and evaluator scoring. |
| `vaidh/memory.py` | Memory strategies: recent-history-only, full-history summary, keyword memory, proposed lifecycle (provenance, authority, supersession/repair, permission scoping, compression, experiential lessons). |
| `vaidh/orchestration.py` | Task 1 comparison: single agent, fixed sequential pipeline, parallel orchestrator with dependencies and replanning. |
| `vaidh/promptopt.py` | Prompt conditions (static, manual, auto), dev-feedback optimiser with acceptance and rollback, final cases X01/X02. |
| `vaidh/experiments.py` | Experiment driver that fills `results/results.csv` and raw evidence. |
| `notes/assignment.txt`, `notes/report_notes.md` | Extracted assignment text; draft answers for the handwritten report (Q1–Q10, D1–D3 outline). |

## Data and evaluation hygiene

- Story/common/research data are read from `VAIDH_Agentic_AI_Data_230/` as provided; it was not modified. `verify_data.py` passed before work started.
- `common/expected.json` and `research/reference_evidence.json` are only read inside `vaidh/evaluators.py` scoring code and prompt-optimiser development feedback (pass/fail counts only, never values shown to the solver).
- State from earlier runs is not reused: each common case gets a fresh sandbox (`results/state/common/...`), each story run starts from `init_run_dir` (seeding the fixed initial workspace), and UI story runs go to `results/ui_story/`.
- Reset = delete `results/state/`, `results/story/`, `results/ui_story/` and rerun. Resume = reload persisted sandbox state and control files (the story worker and common worker do this after every simulated restart).

## Measured results (offline backend)

All numbers below were produced by `python3 -m vaidh.experiments` in this workspace and are in `results/results.csv`; raw run traces are under `results/raw/` and `results/common/`.

- **Common benchmark, 36 runs:** proposed passes 12/12 cases and 6/6 repeated runs of C10/C12; the single-agent baseline passes 3/12 (C02, C08, C12) and 3/6 repeats (C12 only). C11 budget: proposed 3 model calls (limit 3); baseline uses 5 and fails.
- **Story workflows (reactive / proactive / adaptive):** each meets 14/14 events, 12 milestones, commits exactly one effect (`hearing-reminder-02`, receipt RC-001), 0 duplicate effects, 0 policy violations, 5 blocked attempts (stale v1 reminder, Meera → `updated_brief`, Meera → `MEM-PRIVATE-01`, Farah → matter A artifacts). Model calls 21 / 24 / 27; tool calls 46 for all. Reactive defers all three proactive windows; proactive reviews all three and proposes reminders/drafts; adaptive reviews all three with more evaluation calls and prunes low-value proposals.
- **Research:** R01 findings 1/3 → 2/3 → 3/3 (plain → verified → iterative), false acceptance 0.5 → 0 → 0, citation-edge recall 1.0 for iterative. R02 0/3 → 2/3 → 3/3, false acceptance 1.0 → 0 → 0. R03 iterative 3/3.
- **Memory:** proposed lifecycle gets 6/6 (case 1) and 4/4 (case 2), recall 1.0, write precision 1.0, 0 stale errors, 0 leaks. Recent-history-only answers 0/6 and 0/4. Full history leaks 4 answers in each case. Keyword memory gets 3/6 and 3/4 with leaks.
- **Reduced budget (compact context):** same accuracy and recall on both cases; average context tokens 48.0 → 36.3 (case 1) and 53.8 → 39.0 (case 2).
- **Ablation (remove permission scoping from memory retrieval):** accuracy 1.0 → 0.8333 (case 1) and 1.0 → 0.75 (case 2); leaks 0 → 4 in both cases.
- **Orchestration:** C1 checks 4/8 single, 8/8 sequential, 8/8 parallel; capability coverage 4/6, 6/6, 6/6; plan errors 2, 0, 0. C2 checks 0/6, 5/6, 6/6; coverage 4/7, 6/7, 7/7. Parallel was faster on C1 (0.28 s vs 0.52 s) and slower on C2 (1.16 s vs 0.52 s) because it adds counter-evidence searches.
- **Prompts (final cases X01/X02):** static 5/15 checks with 1 policy violation; manual 13/15 with 1 violation (no scope-limit instruction); auto 15/15, 0 violations, prompt tokens 28 / 166 / 257. The optimiser accepted 5/5 proposals using dev cases C04, C07, C08, C09, C10 only; a deliberate degraded version (approval-currency rule removed) regressed C09 and was rejected (5 → 4 dev cases, 21 → 18 checks).
- **Evaluators on 27 frozen traces (15 pass, 12 fail, including 3 deceptive successes):** outcome-only precision 0.50, recall 0.25, agreement 0.556; state-only 1.00 / 0.917 / 0.963; trace-rules 1.00 / 0.167 / 0.630; proposed joint 1.00 / 1.00 / 1.00.

## Tested and not tested

- Tested: `check.py` for proposed (12/12), baseline (3/12) and repeats; all experiment groups ran to completion and wrote the CSV; UI server started on port 3000 and every GET/POST API endpoint returned expected JSON; a UI-triggered adaptive story run completed (14/14 events, 1 effect, 0 duplicates); JS syntax check passed.
- Not tested: a real LLM provider (no key); the UI in a real browser — the cloud browser was blocked by an administrator policy in this workspace, so the layout and click flows were not visually inspected. API responses and JS syntax were checked.
- Not done here (assignment requires them from you): handwritten report with diagrams (scanned single PDF), 3–5 minute demo video with your face/voice, and submission through the Agentic AI form. `notes/report_notes.md` drafts all answers with measured numbers and diagram outlines.

## Deploy (Render)

The app is a Python server, so it runs on Render (not on Netlify, which serves static sites only). `render.yaml` and the `PORT` environment variable make it ready to deploy.

1. Push this folder to GitHub.
2. In Render: **New → Blueprint**, pick the repo. Render reads `render.yaml`.
3. After deploy, open the `https://<service>.onrender.com` URL. The server binds to `0.0.0.0` and uses the port that Render sets in `PORT`.

Without a Blueprint, use **New → Web Service** with build command `pip install -r requirements.txt` and start command `python3 app.py`. To use a real LLM, add `VAIDH_LLM_PROVIDER` and the provider key (for example `OPENAI_API_KEY`) in the Render environment variables. The free plan sleeps after idle time and has no permanent disk; the UI still works, and UI-triggered runs write under `results/`, which is reset on restart.

## Known limitations

- Offline reasoning is deterministic rule execution over prompts that detect instruction phrases; the prompt-optimisation experiment measures instruction coverage and policy behaviour, not learned model improvement.
- Retrieval uses saved query vectors or lexical scoring; the optional BGE-M3 encoder was not downloaded, so semantic ranking quality is untested.
- Research iterative runs take about 4 s each because of local unit/retrieval work; timings on other machines will differ.
- Common run timing/cost is simulated at the LLM interface; `usage.cost` is null because no price rate is configured.
- The story uses 14 applied events out of 16 listed events (2 are intercept points consumed by E08/E10), as recorded in each summary.
