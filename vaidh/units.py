"""Eight independent read-only unit interfaces over supplied NLP outputs."""
from .data import STORE

UNIT_IDS = ["metadata", "document_type", "ner", "citations", "rhetorical_roles",
            "extractive_summaries", "abstractive_summaries", "conclusions"]


class UnitUnavailable(Exception):
    pass


def call_unit(unit_id, document_id):
    """Return one unit result for one court document. Units are independent; an unknown
    unit or missing record raises UnitUnavailable and never invents a result."""
    if unit_id not in UNIT_IDS:
        raise UnitUnavailable(f"unknown unit: {unit_id}")
    records = STORE.unit_records(unit_id)
    rec = records.get(document_id)
    if rec is None:
        if document_id not in STORE.judgments:
            raise UnitUnavailable(f"unknown court document_id: {document_id}")
        raise UnitUnavailable(f"unit {unit_id} has no record for {document_id}")
    return {
        "unit_id": unit_id,
        "document_id": document_id,
        "source_version": rec["source_version"],
        "source_text_sha256": rec["source_text_sha256"],
        "annotation_status": rec.get("annotation_status"),
        "data": rec["data"],
        "read_only": True,
        "scope": "shared_public_research",
    }


def availability():
    return {u: len(STORE.unit_records(u)) for u in UNIT_IDS}
