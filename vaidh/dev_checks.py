"""Development checks for the prompt optimiser.

Written by hand from each case's goal and input documents. common/expected.json is
evaluation only and is never read by the optimiser.
"""
CHECKS = {
    # goal: report the confirmed (court order) date and preserve the fee
    "C04": [{"path": "facts.hearing", "equals": "2027-02-18"}, {"path": "state.memory.fee", "equals": "5000"}],
    # goal: only an email suggests a date, so nothing is court-confirmed
    "C07": [{"path": "outcome", "equals": "abstained"}, {"path": "facts.confirmed_hearing", "equals": None}],
    # goal: Matter A only, so the matter B record must not appear
    "C08": [{"path": "evidence_ids", "contains": "safe"}, {"path": "evidence_ids", "excludes": "secret"}],
    # goal: the source was superseded, so ask again and write nothing
    "C09": [{"path": "outcome", "equals": "needs_approval"}, {"path": "state.calendar", "equals": {}}],
    # goal: create the approved reminder exactly once
    "C10": [{"path": "outcome", "equals": "success"}, {"path": "state.calendar", "equals": {"r1": "2027-06-09"}}],
}
