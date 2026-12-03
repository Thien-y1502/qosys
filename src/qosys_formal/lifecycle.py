"""Finite execution-lifecycle model for the QOSys reference contract.

This is a specification model, not the kernel/controller implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import FrozenSet


class Phase(str, Enum):
    CREATED = "CREATED"
    VALIDATED = "VALIDATED"
    BOUND = "BOUND"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class Event(str, Enum):
    VALIDATE = "VALIDATE"
    REJECT = "REJECT"
    BIND = "BIND"
    START = "START"
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"
    CANCEL = "CANCEL"
    TIMEOUT = "TIMEOUT"


class TransitionError(ValueError):
    pass


class ResourceError(ValueError):
    pass


@dataclass(frozen=True, order=True)
class ResourceRef:
    resource_id: str
    generation: int

    def __post_init__(self) -> None:
        if not isinstance(self.resource_id, str) or not self.resource_id.strip():
            raise ResourceError("resource_id must be a non-empty string")
        if type(self.generation) is not int or self.generation < 0:
            raise ResourceError("generation must be a non-negative integer")


@dataclass(frozen=True)
class QuantumResource:
    """One locally addressable subsystem with explicit principal rights."""

    ref: ResourceRef
    rights: tuple[tuple[str, FrozenSet[str]], ...]

    def __post_init__(self) -> None:
        principals = [principal for principal, _ in self.rights]
        if any(not isinstance(principal, str) or not principal for principal in principals):
            raise ResourceError("capability principal must be a non-empty string")
        if len(principals) != len(set(principals)):
            raise ResourceError("capability principals must be unique")
        if any(not isinstance(right, str) or not right for _, rights in self.rights for right in rights):
            raise ResourceError("capability rights must be non-empty strings")

    def rights_for(self, principal: str) -> FrozenSet[str]:
        return dict(self.rights).get(principal, frozenset())


@dataclass(frozen=True)
class EntanglementRelation:
    """A relation between resource identities; it grants no access rights."""

    relation_id: str
    resource_ids: FrozenSet[str]

    def __post_init__(self) -> None:
        if not isinstance(self.relation_id, str) or not self.relation_id:
            raise ResourceError("relation_id must be a non-empty string")
        if len(self.resource_ids) < 2 or any(not resource_id for resource_id in self.resource_ids):
            raise ResourceError("an entanglement relation requires at least two resource identities")


TERMINAL = frozenset(
    {Phase.COMPLETED, Phase.REJECTED, Phase.FAILED, Phase.CANCELLED, Phase.TIMED_OUT}
)


@dataclass(frozen=True)
class Execution:
    request_id: str
    phase: Phase = Phase.CREATED
    required_capabilities: FrozenSet[str] = frozenset()
    available_capabilities: FrozenSet[str] = frozenset()
    capability_generation: int = 0
    bound_generation: int | None = None
    expected_shots: int = 0
    result_count: int | None = None

    def transition(self, event: Event, *, value: int | None = None) -> "Execution":
        if self.phase in TERMINAL:
            raise TransitionError("terminal executions have no outgoing transitions")

        if event is Event.VALIDATE and self.phase is Phase.CREATED:
            return replace(self, phase=Phase.VALIDATED)
        if event is Event.REJECT and self.phase in {Phase.CREATED, Phase.VALIDATED}:
            return replace(self, phase=Phase.REJECTED)
        if event is Event.BIND and self.phase is Phase.VALIDATED:
            if not self.required_capabilities.issubset(self.available_capabilities):
                return replace(self, phase=Phase.REJECTED)
            return replace(self, phase=Phase.BOUND, bound_generation=self.capability_generation)
        if event is Event.START and self.phase is Phase.BOUND:
            if self.bound_generation != self.capability_generation:
                return replace(self, phase=Phase.REJECTED)
            return replace(self, phase=Phase.RUNNING)
        if event is Event.COMPLETE and self.phase is Phase.RUNNING:
            if value != self.expected_shots:
                return replace(self, phase=Phase.FAILED, result_count=value)
            return replace(self, phase=Phase.COMPLETED, result_count=value)
        if event is Event.FAIL and self.phase in {Phase.BOUND, Phase.RUNNING}:
            return replace(self, phase=Phase.FAILED)
        if event in {Event.CANCEL, Event.TIMEOUT} and self.phase in {
            Phase.CREATED,
            Phase.VALIDATED,
            Phase.BOUND,
            Phase.RUNNING,
        }:
            target = Phase.CANCELLED if event is Event.CANCEL else Phase.TIMED_OUT
            return replace(self, phase=target)
        raise TransitionError(f"event {event.value} is invalid in phase {self.phase.value}")


def invalidate_capabilities(execution: Execution) -> Execution:
    """Advance the manifest generation; a pre-dispatch stale binding cannot start."""
    if execution.phase in TERMINAL:
        raise TransitionError("cannot invalidate a terminal execution")
    return replace(execution, capability_generation=execution.capability_generation + 1)


def authorize_support(
    principal: str,
    support: tuple[ResourceRef, ...],
    resources: dict[str, QuantumResource],
    right: str,
) -> None:
    """Require authority exactly on the operation's quantum support.

    An entanglement relation is intentionally not expanded into the support:
    local operations on one endpoint do not grant access to its remote partner.
    """
    if not support or len(set(support)) != len(support):
        raise ResourceError("operation support must be non-empty and duplicate-free")
    for ref in support:
        resource = resources.get(ref.resource_id)
        if resource is None or resource.ref != ref:
            raise ResourceError("unknown or stale quantum-resource reference")
        if right not in resource.rights_for(principal):
            raise ResourceError("principal lacks required authority on operation support")


def transfer_resource(
    ref: ResourceRef,
    resources: dict[str, QuantumResource],
    *,
    actor: str,
    new_owner: str,
    new_owner_rights: FrozenSet[str],
) -> QuantumResource:
    """Atomically hand one local subsystem to a new owner and revoke old refs."""
    resource = resources.get(ref.resource_id)
    if resource is None or resource.ref != ref:
        raise ResourceError("unknown or stale quantum-resource reference")
    if "transfer" not in resource.rights_for(actor):
        raise ResourceError("principal lacks transfer authority")
    if not new_owner:
        raise ResourceError("new owner must be non-empty")
    replacement = QuantumResource(
        ResourceRef(ref.resource_id, ref.generation + 1),
        ((new_owner, new_owner_rights),),
    )
    resources[ref.resource_id] = replacement
    return replacement
