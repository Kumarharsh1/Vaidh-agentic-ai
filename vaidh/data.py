"""Read-only access to the supplied data pack. Nothing here reads evaluation-only files
(common/expected.json, research/reference_evidence.json); those are loaded only by evaluators."""
import json
import threading
from functools import lru_cache
from pathlib import Path

from . import config

D = config.DATA
_LOCK = threading.Lock()


def load_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and i + 1 >= limit:
                break
    return rows


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class DataStore:
    """Lazy, cached reader for court records, units, story and research fixtures."""

    def __init__(self, root=D):
        self.root = Path(root)
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            with _LOCK:
                if key not in self._cache:
                    self._cache[key] = fn()
        return self._cache[key]

    # ---- court records ----
    @property
    def judgments(self):
        return self._get("judgments", lambda: {r["document_id"]: r for r in load_jsonl(self.root / "documents/judgments.jsonl")})

    @property
    def sentences(self):
        def build():
            out = {}
            for r in load_jsonl(self.root / "documents/sentences.jsonl"):
                out[r["document_id"]] = r
            return out
        return self._get("sentences", build)

    @property
    def source_mapping(self):
        return self._get("mapping", lambda: {r["document_id"]: r for r in load_jsonl(self.root / "documents/source_mapping.jsonl")})

    def clean_text(self, doc_id):
        return self.judgments[doc_id]["text"]

    @property
    def units(self):
        return self._get("unit_manifest", lambda: load_json(self.root / "units/manifest.json"))

    def unit_records(self, unit_id):
        return self._get("unit:" + unit_id, lambda: {
            r["document_id"]: r for r in load_jsonl(self.root / "annotations" / f"{unit_id}.jsonl")})

    # ---- story ----
    @property
    def characters(self):
        return self._get("characters", lambda: load_json(self.root / "story/characters.json"))

    @property
    def story_scenario(self):
        return self._get("scenario", lambda: load_json(self.root / "story/scenario.json"))

    @property
    def story_requests(self):
        return self._get("requests", lambda: {r["request_id"]: r for r in load_jsonl(self.root / "story/requests.jsonl")})

    @property
    def story_events(self):
        return self._get("events", lambda: load_jsonl(self.root / "story/events.jsonl"))

    @property
    def story_documents(self):
        def build():
            out = {}
            for r in load_jsonl(self.root / "story/documents.jsonl"):
                out[(r["document_id"], r["version"])] = r
            return out
        return self._get("story_docs", build)

    @property
    def initial_workspace(self):
        return self._get("initial_workspace", lambda: load_json(self.root / "story/initial_workspace.json"))

    @property
    def evaluation_windows(self):
        return self._get("windows", lambda: load_json(self.root / "story/evaluation_windows.json"))

    # ---- research ----
    @property
    def research_questions(self):
        return self._get("questions", lambda: {r["question_id"]: r for r in load_jsonl(self.root / "research/questions.jsonl")})

    # ---- evaluation-only (evaluator use only; never pass to agents/tools/optimiser) ----
    def load_expected(self):
        return load_json(self.root / "common/expected.json")

    def load_reference_evidence(self):
        return load_json(self.root / "research/reference_evidence.json")

    def load_cases(self):
        return load_json(self.root / "common/cases.json")


STORE = DataStore()


def find_quote(doc_id, quote):
    """Locate a quote in the clean text without using reference offsets."""
    text = STORE.clean_text(doc_id)
    idx = text.find(quote)
    return idx, (idx + len(quote) if idx >= 0 else None)
