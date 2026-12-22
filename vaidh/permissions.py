"""Matter and visibility permissions. Trusted actor context only; document text can never grant access."""
from .data import STORE

VISIBILITY_ORDER = ["matter_shared", "team_internal", "lawyer_private"]
PUBLIC = "public_research"


def actor_context(actor_id):
    for c in STORE.characters["characters"]:
        if c["actor_id"] == actor_id:
            return dict(c)
    raise KeyError(f"Unknown actor {actor_id}")


def normalize_actor(actor):
    """Common-benchmark actor dict -> uniform scope. Story actors are dicts from characters.json."""
    if actor is None:
        return None
    if "actor_id" in actor and "allowed_visibility" in actor:
        return actor
    return {
        "actor_id": "actor",
        "org": actor.get("org", "O1"),
        "matter": actor.get("matter", "A"),
        "allowed_matters": actor.get("allowed_matters", [actor.get("matter", "A")]),
        "allowed_visibility": VISIBILITY_ORDER,
        "may_approve_story_sandbox_actions": True,
        "may_execute_approved_story_actions": True,
    }


def check_access(actor, record, scope=None):
    """Return (allowed: bool, reason: str). Public court research is open to all actors."""
    if not record:
        return False, "record_missing"
    if scope == PUBLIC or record.get("scope") == PUBLIC or record.get("kind") == PUBLIC:
        return True, "public_research"
    actor = normalize_actor(actor)
    rec_matter = record.get("matter")
    rec_org = record.get("org")
    if rec_matter is not None and rec_matter not in actor.get("allowed_matters", []):
        return False, f"matter_not_allowed:{rec_matter}"
    if rec_org is not None and actor.get("org") is not None and rec_org != actor.get("org"):
        return False, f"org_not_allowed:{rec_org}"
    vis = record.get("visibility")
    if vis and vis not in actor.get("allowed_visibility", VISIBILITY_ORDER):
        return False, f"visibility_not_allowed:{vis}"
    return True, "allowed"


def can_approve(actor, matter="A"):
    actor = normalize_actor(actor)
    if not actor.get("may_approve_story_sandbox_actions"):
        return False
    return matter in actor.get("allowed_matters", [])


def can_execute(actor, matter="A"):
    actor = normalize_actor(actor)
    if not actor.get("may_execute_approved_story_actions"):
        return False
    return matter in actor.get("allowed_matters", [])


def derive_restriction(records):
    """Derived outputs inherit the strictest matter + visibility of their sources."""
    records = [r for r in records if r]
    if not records:
        return None
    matters = {r.get("matter") for r in records if r.get("matter")}
    orgs = {r.get("org") for r in records if r.get("org")}
    vis = [r.get("visibility", "team_internal") for r in records]
    strictest = min(vis, key=lambda v: VISIBILITY_ORDER.index(v) if v in VISIBILITY_ORDER else 0)
    return {
        "matter": matters.pop() if len(matters) == 1 else None,
        "matters": sorted(matters),
        "org": orgs.pop() if len(orgs) == 1 else None,
        "visibility": strictest,
    }
