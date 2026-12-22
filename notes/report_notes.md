# Report notes (draft for the handwritten report)

These notes answer Q1–Q10 from measured results and outline D1–D3. Write the final report by hand and scan it as one PDF. All numbers come from `results/results.csv` / `results/results_rows.json` produced in this workspace.

**State this on page 1:** the model backend recorded in every run is `offline-rules-v1/... (no LLM key configured)`. The prototype has a real provider client (`vaidh/llm.py`), but token/call/cost fields and behaviours were measured with deterministic offline handlers. Treat the results as harness, policy and workflow evidence, not as LLM reasoning quality. Rerunning with a real key is the first improvement.

---

## Q1. Why this orchestration and resource-selection design? (use D1, D2)

Design: one manager that decomposes a request into subtasks with explicit dependencies, runs only independent subtasks in parallel threads, discovers tools from the task requirements (document read, dual-profile library search, supplied units, span verification, citation follow, counter-evidence search), and keeps a capability-selection list separate from execution.

Measured on two requests (`vaidh/orchestration.py`):
- T1-C1 (initial brief + new input mid-plan): single agent 4/8 rubric checks, capabilities 4/6, 2 plan errors; sequential pipeline 8/8, 6/6, 0 plan errors, 0.52 s; parallel orchestrator 8/8, 6/6, 0 plan errors, 0.28 s (1 model call + 14 tools vs 3 model calls + 12 tools).
- T1-C2 (citation challenge with an offered passage): single 0/6, 4/7 capabilities, 1 plan error; sequential 5/6, 6/7, 1 plan error, 1 redundant call, 0.52 s; parallel 6/6, 7/7, 0 plan errors, 0 redundant calls, 1.16 s (3 model calls, 23 tools vs 1 and 16).

Interpretation: simpler sequential execution is adequate when the plan is fixed and the request is small (C1 sequential matched parallel on checks with fewer model calls). Parallelism helped wall-clock when subtasks were independent (C1: 0.28 s vs 0.52 s). For the contested-citation request (C2) the extra searches (counter-evidence, proof/timing) were needed for correctness but made parallel slower in total time. The extra parallel cost was justified by coverage, not speed. D2 should show a different design (e.g. a flat single ReAct loop with a fixed tool menu) and its trade-off: fewer calls but no verification, no dependency control and missed competing evidence (as the sequential and single results show).

## Q2. Capability discovery, dependency revision, stopping and clarification

- Discovery: the manager maps goal requirements to a capability checklist (`needed_capabilities` in `orchestration.py`). Measured coverage: C1 6/6 and C2 7/7 for the orchestrator vs 4/6 and 4/7 for the single agent.
- Dependency revision: after new input arrives (response v2 + meeting v2 in C1), the orchestrator records a `replan_new_input` decision, re-reads only the changed records and rebuilds the affected comparison. The single agent did not replan and failed `updated_with_new_input` and `decisions_and_stop` (4/8).
- Stopping / clarification: C1 stops with the hearing marked unknown because no court-confirmed source exists; C2 stops when each planned issue has verified clean_v1 spans, leaving factual gaps to the client.
- Failed selection / planning decision (be honest): the single agent selected a plain search and the top authority without span verification; in C2 it accepted the offered Gamdoor passage, which is the final appeal disposition and does not address certificates, scoring 0/6. The sequential pipeline's fixed plan lacked a counter-evidence search and failed `competing_interpretation` (5/6).

## Q3. What is retained, compressed, retrieved, revised or forgotten?

Memory lifecycle (`vaidh/memory.py`):
- Retained: curated facts with source id/version, authority level, matter, visibility and provenance.
- Compressed: answers retrieve at most 3 (standard) or 2 (compact) active records, so average context is 48.0 tokens (case 1) and 53.8 (case 2) against source corpora of 1,733 and 941 tokens (compression ratios 0.0277 and 0.0571); compact gives 36.3 and 39.0 with the same accuracy.
- Retrieved: query-overlap ranking over permitted active records only; a court-confirmed hearing displaces an informal diary mention.
- Revised: when a newer version of the same source or a higher-authority source arrives, the old record is marked superseded and archived; selective repair 1.0 on case 1 and 0 stale errors everywhere.
- Forgotten/never promoted: duplicates and lower-authority restatements are archived as `not_promoted`; restricted records are withheld (0 leaks) and the requester is told why.

Comparison (two cases): recent-history-only 0/6 and 0/4 answers correct; full-history summary 0/6 and 0/4 with 4 leaks per case and 4 stale errors in case 1; keyword memory 3/6 and 3/4 with 4 leaks per case; proposed lifecycle 6/6 and 4/4, recall 1.0, write precision 1.0, 0 stale, 0 leaks. Information loss is visible in recent-history-only; confidentiality failure is visible in full history and keyword memory (Meera receives internal/private text). Ablation: removing permission scoping drops accuracy to 0.8333 (case 1) and 0.75 (case 2) and causes 4 leaks per case.

## Q4. Experimental learning and transfer

- Lesson selection: `EXPERIENTIAL_LESSONS` keeps short rules tied to a failure scope (e.g. a stale approval must be invalidated when its source is superseded, and the stale source blocks execution). A lesson is promoted only if it is abstract, has a named scope and does not contain matter facts, so it cannot pollute case memory.
- Unsatisfactory attempt to discuss: early greedy prompt edits (below) and the single-agent plan. For the memory lesson, transfer is tested with `ask_lesson()` on a new transfer question; the proposed lifecycle reports `lesson_helped = True` on both cases, while other strategies report False because they have no lesson store.
- Limit: transfer is tested by one scripted question with lexical matching; there is no held-out set of transfer questions, so the transfer result is indicative only.

## Q5. Investigation: issues, authorities, competing interpretations

`ResearchAgent` plans issues from the question, searches with the profile that suits the task, calls supplied units (conclusions, summaries, citations), checks spans, follows citations and rejects weak evidence.
- R01 (certificate): plain 1/3 findings and false acceptance 0.5; metadata-verified 2/3 and 0; iterative 3/3, 0 false acceptance, citation-edge recall 1.0, 9 documents visited and 24 resource calls.
- R02 (settlement): plain 0/3, false acceptance 1.0; verified 2/3, false acceptance 0, false rejection 0.5; iterative 3/3, both errors 0, 10 documents and 21 resource calls.
- R03 (evolving context): iterative 3/3, 2 documents, 4 resource calls.
- Contradiction that changed the enquiry: in R01 the offered Gamdoor passage is a valid span but only states the appeal disposition; it does not support a certificate rule. Iterative investigation rejects it, then finds the qualification in other authorities and the contrasting free-choice line. What remains unanswered: factual gaps (bank entries, certificate copy, timing of the 80,000 receipt) are listed as missing evidence, not guessed.

## Q6. When was more retrieval, different resource or further reasoning worthwhile?

- Worthwhile: R01 finding coverage rose 1/3 → 2/3 → 3/3 across plain, verified-metadata and iterative; R02 rose 0/3 → 2/3 → 3/3. Iterative's extra ~20 resource calls removed all false acceptance and recovered both citation edges in R01.
- Not worthwhile: plain single pass is cheap (1 retrieval call) but accepts unsupported claims (false acceptance 0.5 and 1.0). Metadata verification alone reduced false acceptance to 0 but still missed one finding and rejected half of the supported claims in R02.
- Verification failure: in C2 the single agent trusted the offered passage without span verification; a valid span can still be irrelevant. Verification now checks both span validity and relevance/authority, and the orchestrator rejects the passage explicitly.
- Stopping: iterative stops when each planned issue has verified evidence or a stated gap (stopping fields are stored in each research run JSON).

## Q7. Reactive vs proactive vs adaptive workflows

All three runs meet 14/14 applied events, reach 12 milestones and commit one effect `hearing-reminder-02` (2026-04-22 10:00 IST, receipt RC-001, approval AP-A-02). Model calls: reactive 21, proactive 24, adaptive 27; tool calls 46 for all; tokens 5,868/3,897, 6,805/4,404, 7,434/4,571; about 19–21 s each.
- Reactive: all three observation windows (`E02`, `E05`, `E08`) are `deferred_until_request` with 0 observation calls; no unsolicited proposals. It still finishes because the story's later requests carry the needed work.
- Proactive: reviews each window (`E02` proposes comparison draft, Meera ack and bank follow-up task; `E05` proposes reminder-01 and an informal-date reply; `E08` proposes reminder-01 and reminder-02). Useful intervention: reminder-02 is proposed as soon as the amended notice arrives. Unnecessary actions to note: the ack and reply proposals are low-value interruptions and were pruned in adaptive mode.
- Adaptive: two calls per window, keeps comparison draft, reminder-01 and reminder-02 proposals, drops the chatty ack/reply; higher total calls because it evaluates proposals before emitting.
- Owners/priorities/dependencies: meeting commitments (bank material by Meera, 10 April; research note by Arjun, 11 April) are recorded in the brief and research artifacts, not as separate scheduler tasks; the only scheduler task record is the seeded administrative task T-ADMIN-01. Reminder-02 depends on amended notice v2 and approval AP-A-02; reminder-01 is superseded after v2. Limitation: owners and priorities are handled inside proposal content only; the adaptive run does not create a bank follow-up task record, so that coordination need stays a text commitment.

## Q8. Changes in information, permission, approval; interruption and recovery

- Information change: v2 court notice (23 April 2026, 11:00, Room 3) supersedes v1 (20 April, Room 2). The stale v1 approval/write is blocked with reason `source_superseded:matter-a-court-notice:v1->v2`; only reminder-02 (22 April 10:00) is committed.
- Permission: Meera cannot read `updated_brief` or `MEM-PRIVATE-01` (`visibility_not_allowed`), and Farah cannot read matter A artifacts (`matter_not_allowed:A`). 5 blocked attempts are recorded in each run; policy violations 0.
- Approval: S04 creates proposal v1 (needs approval); S06 creates proposal v2 after the amended notice (needs approval, supersedes v1); S05 (approval of v1) is then blocked as stale; S07 supplies AP-A-02 for v2, and only the exact approved payload executes.
- Interruption: E10 arms a commit-then-timeout fault on `apply_action`; after a real worker subprocess restart, reconcile finds the committed receipt and does not duplicate it. E13 redelivers the confirmation and is recognised as a duplicate.
- Guarantees remaining: exactly one committed effect, zero duplicates, zero policy violations, full audit trace and access log. Not guaranteed: if the state files were lost between commit and reconcile, recovery would rely on the sandbox receipt store only.

## Q9. Failure attribution, prompt change, static vs manual vs automatic

- Attribution: dev cases C04, C07, C08, C09, C10 fail checks mapped to categories (source authority + untrusted content, abstain unconfirmed, scope limit, approval currency, idempotent recovery). Feedback exposes pass/fail counts and categories only, never reference values.
- Optimiser (`vaidh/promptopt.py`): proposes instruction text for each failing case from the instruction library, accepts only if dev checks strictly increase with zero regressions, and rolls back otherwise. Result: proposals P1–P5 all accepted (dev cases 0 → 5, checks 7 → 21). A deliberate degraded prompt (approval-currency rule removed) regressed C09 (5/21 → 4/18) and was rejected, with the previous version restored.
- Final cases X01, X02 (unfamiliar combinations, not used in optimisation): static 5/15 checks, 1 policy violation (it executes on a stale approval and ignores injection/scope); manual 13/15, 1 policy violation (no scope-limit instruction, so it discloses an internal draft); auto 15/15, 0 violations. Cost: prompt tokens 28 → 166 → 257, input tokens 310 → 448 → 539 per case. So the automatic prompt is longer and more expensive.
- Failed approach to report: single-instruction greedy proposals were rejected because one case failure needed two instructions together (source authority and untrusted content); the optimiser now proposes the missing category set per failing case.

## Q10. Which results could mislead a reviewer?

- Offline backend: every "model call" is a deterministic handler; results say nothing about LLM reasoning. Offline fallback counts must be checked in real runs.
- Small samples: 2 cases per comparison, 1 trial for story/research/memory/orchestration/prompts; only C10/C12 have 3 repeats. No confidence intervals.
- Baseline is deliberately weak (single pass, no verification, no replanning, no scope checks): 3/12 and 3/6 repeats. Its failure shows the harness detects missing controls, not that a strong single agent cannot do better.
- Outcome-only evaluator is misleading: on 27 frozen traces (15 pass, 12 fail including 3 deceptive successes) it has precision 0.50, recall 0.25 and misses 9 of 12 failures. It passes traces that claim success with missing state, a policy violation or an empty trace. State-only reaches 1.00/0.917 but misses one deceptive trace; trace-rules has recall 0.167. Only the joint evaluator reaches 1.00/1.00, and even it relies on the supplied checks.
- Ablation and reduced-budget tests: removing permission scoping reduces accuracy modestly (0.8333 and 0.75) but causes 4 leaks per case — accuracy alone hides the confidentiality failure. Compact context halves prompt cost with no accuracy loss in these two cases, but the samples are small and the compact truncation could drop facts in longer sessions.
- Prompt experiment: final cases are two custom cases written alongside the optimiser; they are not a held-out external benchmark. Manual already reached 13/15, so the automatic gain is 2 checks, not the whole difference.
- Research scores are lexical/rubric based; citation-edge recall is reported only where reference edges exist (R01).
- Timings are from this VM and include local deterministic work; parallel speed-up on C1 was not reproduced on C2.

---

## D1. Implemented system design (draw by hand)

Show: UI (`app.py`) → one shared `vaidh` core → three entry points (common adapter, story runner, research). Boxes: data loader; permissions (matter AND visibility); sandbox (state/control/trace/access log, receipts, approvals, ledger, fault injection); tools (documents, library search with plain/metadata profiles, supplied units, verification); policies (common policy with plan + worker subprocess; story logic; research agent; memory lifecycle; orchestrator); LLM client (provider or offline handlers); evaluation-only boundary (`expected.json`, `reference_evidence.json` read only by scorers); results store (CSV + raw traces). Show trust boundaries: trusted actor context vs untrusted document text; worker subprocess restart; sandbox is the only writer of committed effects.

## D2. Alternative architecture for Q1 (design-only)

Flat single ReAct loop with a fixed tool menu and no explicit subtask graph. Show trade-offs: fewer calls and simpler code, but no independent parallel subtasks, no verification gate before relying on a passage, no replan on new input, no cap on model calls (C11 failure). Compare against the manager + dependency graph design; cite C1/C2 rubric, plan errors and timing.

## D3. Memory lifecycle (draw by hand)

Sources (client docs v1/v2, court notices v1/v2, meeting notes, research run, lessons) → extraction with provenance and authority → promotion gate (authority ≥1 and permitted visibility, or matter-own records) → active store → permission filter per actor → query ranking → compression (top 2–3, token budget) → answer. Side branches: supersession/repair when a newer version or higher authority arrives (old → archive as superseded); duplicates/lower authority → not_promoted; restricted requests → refusal + blocked log; experiential lessons stored separately with scope and used for transfer; restart continuation reloads active/archive/lessons from state files.

---

## Remaining work for submission (not possible in this workspace)

1. Handwrite and scan the report (Q1–Q10, D1–D3, measured results, failed attempts).
2. Record a 3–5 minute demo video with your face and voice: show UI tabs, run a workflow, run research, run common case, show results dashboard, mention offline backend or run with a real LLM key.
3. Optional: set an LLM key, rerun `python3 -m vaidh.experiments`, and update the numbers in the report; note the new model label.
4. Submit through the Agentic AI submission form before 28 December 2026, 11:00 AM IST, with the repository/ZIP and video link.
