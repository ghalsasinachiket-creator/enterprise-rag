"""Access policy, expressed as a Qdrant filter that runs INSIDE the vector search.

Policy
------
- Public chunks (tier 0) are visible to every authenticated user, in every department.
- Internal and confidential chunks are visible only when BOTH hold:
    1. the chunk's department is one of the user's departments (or the user has "*"), and
    2. the chunk's tier is at or below the user's clearance.

Restricted chunks are filtered before ranking, so they are never retrieved, never re-ranked and never
reach the LLM. Nothing relies on prompt instructions such as "do not reveal X".

`is_allowed` is the same policy in plain Python. It is used for tests and as a defence-in-depth check
on every result before it leaves the retriever.
"""
from qdrant_client import models

from .auth import ALL_DEPARTMENTS, Principal


def access_filter(p: Principal) -> models.Filter:
    public = models.FieldCondition(key="tier_level", range=models.Range(lte=0))
    departments = [d for d in p.departments if d != ALL_DEPARTMENTS]
    if p.clearance_level <= 0 or (not departments and ALL_DEPARTMENTS not in p.departments):
        return models.Filter(must=[public])

    tiered_conditions = [models.FieldCondition(key="tier_level", range=models.Range(lte=p.clearance_level))]
    if ALL_DEPARTMENTS not in p.departments:
        tiered_conditions.append(
            models.FieldCondition(key="department", match=models.MatchAny(any=departments)))
    return models.Filter(should=[public, models.Filter(must=tiered_conditions)])


def is_allowed(p: Principal, department: str, tier_level: int) -> bool:
    if tier_level <= 0:
        return True
    if tier_level > p.clearance_level:
        return False
    return ALL_DEPARTMENTS in p.departments or department in p.departments


def combine_filters(*filters: models.Filter | None) -> models.Filter | None:
    """AND filters together. A user-supplied filter can only narrow the access filter, never widen it."""
    active = [f for f in filters if f is not None]
    return models.Filter(must=active) if active else None
