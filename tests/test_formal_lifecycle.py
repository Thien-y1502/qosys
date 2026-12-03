from __future__ import annotations

import unittest
from itertools import product

from qosys_formal.lifecycle import (
    Event,
    EntanglementRelation,
    Execution,
    Phase,
    QuantumResource,
    ResourceError,
    ResourceRef,
    TERMINAL,
    TransitionError,
    authorize_support,
    invalidate_capabilities,
    transfer_resource,
)


class FormalLifecycleTests(unittest.TestCase):
    def test_fail_closed_capability_binding(self):
        execution = Execution(
            "request-1",
            required_capabilities=frozenset({"physical_qpu"}),
            available_capabilities=frozenset({"statevector"}),
        )
        execution = execution.transition(Event.VALIDATE).transition(Event.BIND)
        self.assertEqual(execution.phase, Phase.REJECTED)

    def test_stale_manifest_rejected_before_dispatch(self):
        execution = Execution(
            "request-2",
            required_capabilities=frozenset({"statevector"}),
            available_capabilities=frozenset({"statevector"}),
        )
        execution = execution.transition(Event.VALIDATE).transition(Event.BIND)
        execution = invalidate_capabilities(execution)
        execution = execution.transition(Event.START)
        self.assertEqual(execution.phase, Phase.REJECTED)

    def test_success_requires_shot_conservation(self):
        execution = Execution("request-3", expected_shots=8)
        execution = execution.transition(Event.VALIDATE)
        execution = execution.transition(Event.BIND)
        execution = execution.transition(Event.START)
        self.assertEqual(execution.transition(Event.COMPLETE, value=8).phase, Phase.COMPLETED)
        self.assertEqual(execution.transition(Event.COMPLETE, value=7).phase, Phase.FAILED)

    def test_terminal_states_are_absorbing(self):
        for terminal in TERMINAL:
            execution = Execution("request-4", phase=terminal)
            for event in Event:
                with self.subTest(phase=terminal, event=event), self.assertRaises(TransitionError):
                    execution.transition(event)

    def test_bounded_event_sequences_preserve_state_invariants(self):
        start = Execution(
            "request-5",
            required_capabilities=frozenset({"statevector"}),
            available_capabilities=frozenset({"statevector"}),
            expected_shots=4,
        )
        for length in range(1, 5):
            for events in product(tuple(Event), repeat=length):
                execution = start
                for event in events:
                    try:
                        execution = execution.transition(event, value=4)
                    except TransitionError:
                        break
                    if execution.phase is Phase.BOUND:
                        self.assertEqual(execution.bound_generation, execution.capability_generation)
                    if execution.phase is Phase.RUNNING:
                        self.assertEqual(execution.bound_generation, execution.capability_generation)
                    if execution.phase is Phase.COMPLETED:
                        self.assertEqual(execution.result_count, execution.expected_shots)
                    if execution.phase in TERMINAL:
                        break

    def test_entanglement_does_not_expand_local_operation_authority(self):
        left = QuantumResource(ResourceRef("q-left", 0), (("alice", frozenset({"operate", "measure"})),))
        right = QuantumResource(ResourceRef("q-right", 0), (("bob", frozenset({"operate", "measure"})),))
        resources = {left.ref.resource_id: left, right.ref.resource_id: right}
        relation = EntanglementRelation("pair-1", frozenset({"q-left", "q-right"}))

        # The cross-principal entanglement relation is recorded, but local work
        # on either endpoint remains authorized only by that endpoint's grant.
        self.assertEqual(relation.resource_ids, frozenset(resources))
        authorize_support("alice", (left.ref,), resources, "measure")
        authorize_support("bob", (right.ref,), resources, "operate")
        with self.assertRaises(ResourceError):
            authorize_support("alice", (left.ref, right.ref), resources, "operate")

    def test_resource_handoff_increments_generation_and_revokes_old_owner(self):
        old = QuantumResource(
            ResourceRef("q0", 4),
            (("alice", frozenset({"operate", "transfer"})),),
        )
        resources = {"q0": old}
        new = transfer_resource(
            old.ref,
            resources,
            actor="alice",
            new_owner="bob",
            new_owner_rights=frozenset({"operate", "measure", "transfer"}),
        )
        self.assertEqual(new.ref, ResourceRef("q0", 5))
        authorize_support("bob", (new.ref,), resources, "measure")
        with self.assertRaises(ResourceError):
            authorize_support("alice", (old.ref,), resources, "operate")

    def test_invalid_resource_authority_objects_reject_ambiguous_state(self):
        with self.assertRaises(ResourceError):
            ResourceRef("q0", True)
        with self.assertRaises(ResourceError):
            QuantumResource(
                ResourceRef("q0", 0),
                (("alice", frozenset({"operate"})), ("alice", frozenset({"measure"}))),
            )
        with self.assertRaises(ResourceError):
            EntanglementRelation("invalid-pair", frozenset({"q0"}))


if __name__ == "__main__":
    unittest.main()
