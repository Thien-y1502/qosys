from __future__ import annotations

import json
import unittest
from pathlib import Path

from qosys_formal.syscall_abi import (
    HandleTable,
    IpcQueue,
    SyscallError,
    U32_MAX,
    rights_from_mask,
    rights_to_mask,
)


SEND = {"SEND", "CLOSE"}
RECEIVE = {"RECEIVE", "CLOSE"}
TRANSFER = {"TRANSFER", "CLOSE"}
CLOSE = {"CLOSE"}


class SyscallAbiReferenceTests(unittest.TestCase):
    def setUp(self):
        self.sender = HandleTable(max_slots=16)
        self.receiver = HandleTable(max_slots=16)
        self.send_ep = self.sender.install("endpoint", SEND)
        self.recv_ep = self.receiver.install("endpoint", RECEIVE)
        self.queue = IpcQueue()

    def assert_errno(self, expected: str, callable_, *args, **kwargs):
        with self.assertRaises(SyscallError) as caught:
            callable_(*args, **kwargs)
        self.assertEqual(caught.exception.errno, expected)
        return caught.exception

    def test_contract_bounds_match_frozen_abi(self):
        contract_path = Path(__file__).parents[1] / "interfaces" / "qosys.sys.v0.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        self.assertEqual(self.queue.MAX_PAYLOAD, contract["limits"]["max_ipc_payload_bytes"])
        self.assertEqual(self.queue.MAX_HANDLES, contract["limits"]["max_handles_per_ipc_message"])
        self.assertEqual(self.queue.MAX_MESSAGES, contract["limits"]["max_ipc_messages_per_endpoint"])
        self.assertEqual(self.queue.MAX_QUEUED_BYTES, contract["limits"]["max_queued_payload_bytes_per_endpoint"])
        self.assertEqual(contract["errors"]["5"], "EACCES")
        self.assertEqual(contract["errors"]["6"], "ESTALE")

    def test_rights_mask_matches_frozen_abi_and_rejects_unknown_bits(self):
        contract_path = Path(__file__).parents[1] / "interfaces" / "qosys.sys.v0.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        self.assertEqual(contract["handle_right_bits"], {
            "SEND": 1,
            "RECEIVE": 2,
            "WAIT": 4,
            "CANCEL": 8,
            "READ_RESULT": 16,
            "TRANSFER": 32,
            "CLOSE": 64,
        })
        rights = {"SEND", "READ_RESULT", "CLOSE"}
        mask = rights_to_mask(rights)
        self.assertEqual(mask, 81)
        self.assertEqual(rights_from_mask(mask), frozenset(rights))
        self.assert_errno("EINVAL", rights_from_mask, 1 << 31)
        self.assert_errno("EINVAL", rights_from_mask, True)
        self.assert_errno("EINVAL", rights_from_mask, 0)
        self.assert_errno("EINVAL", rights_to_mask, {"READ_RESULT"})

    def test_token_is_lookup_key_not_encoded_authority(self):
        token = self.sender.install("object", {"READ_RESULT", "CLOSE"})
        self.assertEqual(token >> 32, 1)
        self.assertEqual(token & 0xFFFFFFFF, 1)
        self.assert_errno("ESTALE", self.sender.resolve, (2 << 32) | 1)
        self.assert_errno("ESTALE", self.sender.resolve, token ^ (1 << 32))
        self.assert_errno("EACCES", self.sender.resolve, token, "SEND")

    def test_rights_are_validated_and_transfer_subset_is_enforced(self):
        with self.assertRaises(SyscallError) as invalid:
            self.sender.install("object", {"SUPERUSER"})
        self.assertEqual(invalid.exception.errno, "EINVAL")
        self.assert_errno("EACCES", self.sender.resolve, self.send_ep, "RECEIVE")
        source = self.sender.install("object", {"TRANSFER", "READ_RESULT", "CLOSE"})
        self.assert_errno("EACCES", self.sender.transfer, source, self.receiver, {"SEND", "CLOSE"})
        self.sender.resolve(source, "TRANSFER")

    def test_transfer_installs_fresh_receiver_token_and_revokes_source(self):
        source = self.sender.install("object-A", {"TRANSFER", "READ_RESULT", "CLOSE"})
        target = self.sender.transfer(source, self.receiver, {"READ_RESULT", "CLOSE"})
        # Numeric tokens are process-local and may coincide across tables.
        self.assertNotEqual(target, self.recv_ep)
        self.assertEqual(self.receiver.resolve(target).object_id, "object-A")
        self.assertEqual(self.receiver.resolve(target).rights, frozenset({"READ_RESULT", "CLOSE"}))
        self.assert_errno("ESTALE", self.sender.resolve, source)

    def test_close_advances_generation_and_stale_token_never_resolves(self):
        table = HandleTable(max_slots=1)
        first = table.install("one", {"CLOSE"})
        table.close(first)
        second = table.install("two", {"CLOSE"})
        self.assertEqual(first & 0xFFFFFFFF, second & 0xFFFFFFFF)
        self.assertEqual(second >> 32, (first >> 32) + 1)
        self.assert_errno("ESTALE", table.resolve, first)

    def test_generation_wrap_retires_slot_permanently(self):
        table = HandleTable(max_slots=1)
        slot = 0
        table.next_generation[slot] = U32_MAX
        last = table.install("last-generation", CLOSE)
        self.assertEqual(last, (U32_MAX << 32) | slot)
        table.close(last)
        self.assert_errno("ENOSPC", table.install, "must-not-reuse", CLOSE)
        self.assert_errno("ESTALE", table.resolve, last)

    def test_send_and_receive_atomically_deliver_subset_handle(self):
        source = self.sender.install("result-object", {"TRANSFER", "READ_RESULT", "CLOSE"})
        self.queue.send(self.sender, self.send_ep, self.receiver, b"payload", [(source, {"READ_RESULT", "CLOSE"})])
        self.assert_errno("ESTALE", self.sender.resolve, source)
        self.assertEqual(self.queue.queued_messages, 1)
        self.assertEqual(self.queue.queued_bytes, 7)
        pending_token = (1 << 32) | 1
        self.assert_errno("ESTALE", self.receiver.resolve, pending_token)
        received = self.queue.receive(self.receiver, self.recv_ep, 7, 1)
        self.assertEqual(received.payload, b"payload")
        self.assertEqual(received.handles, (pending_token,))
        entry = self.receiver.resolve(pending_token, "READ_RESULT")
        self.assertEqual(entry.object_id, "result-object")
        self.assertEqual(entry.rights, frozenset({"READ_RESULT", "CLOSE"}))
        self.assertEqual((self.queue.queued_messages, self.queue.queued_bytes), (0, 0))

    def test_receive_enospc_preserves_message_and_transfer_result(self):
        source = self.sender.install("result-object", {"TRANSFER", "READ_RESULT", "CLOSE"})
        self.queue.send(self.sender, self.send_ep, self.receiver, b"12345", [(source, {"READ_RESULT", "CLOSE"})])
        error = self.assert_errno("ENOSPC", self.queue.receive, self.receiver, self.recv_ep, 4, 1)
        self.assertEqual((error.required_payload, error.required_handles), (5, 1))
        self.assertEqual((self.queue.queued_messages, self.queue.queued_bytes), (1, 5))
        self.assert_errno("ESTALE", self.receiver.resolve, (1 << 32) | 1)
        self.assertEqual(self.queue.receive(self.receiver, self.recv_ep, 5, 1).payload, b"12345")

    def test_full_queue_returns_eagain_without_revoking_source(self):
        source = self.sender.install("transfer-me", {"TRANSFER", "READ_RESULT", "CLOSE"})
        for index in range(self.queue.MAX_MESSAGES):
            self.queue.send(self.sender, self.send_ep, self.receiver, bytes([index]))
        self.assert_errno("EAGAIN", self.queue.send, self.sender, self.send_ep, self.receiver, b"x", [(source, {"READ_RESULT", "CLOSE"})])
        self.assertEqual(self.sender.resolve(source, "TRANSFER").object_id, "transfer-me")
        self.assertEqual(self.queue.queued_messages, self.queue.MAX_MESSAGES)
        self.assertEqual(self.queue.queued_bytes, self.queue.MAX_MESSAGES)
        self.assertEqual(len(self.receiver.entries), 1)

    def test_receiver_capacity_failure_is_atomic(self):
        receiver = HandleTable(max_slots=1)
        recv_ep = receiver.install("endpoint", RECEIVE)
        source = self.sender.install("transfer-me", {"TRANSFER", "READ_RESULT", "CLOSE"})
        with self.assertRaises(SyscallError) as caught:
            self.queue.send(self.sender, self.send_ep, receiver, b"x", [(source, {"READ_RESULT", "CLOSE"})])
        self.assertEqual(caught.exception.errno, "ENOSPC")
        self.sender.resolve(source, "TRANSFER")
        self.assertEqual(self.queue.queued_messages, 0)
        self.assertEqual(receiver.resolve(recv_ep, "RECEIVE").object_id, "endpoint")
        self.assertEqual(len(receiver.entries), 1)

    def test_send_rejects_bad_inputs_and_duplicate_transfers_without_mutation(self):
        source = self.sender.install("transfer-me", {"TRANSFER", "READ_RESULT", "CLOSE"})
        self.assert_errno("EINVAL", self.queue.send, self.sender, self.send_ep, self.receiver, "not-bytes")
        self.assert_errno("EINVAL", self.queue.send, self.sender, self.send_ep, self.receiver, b"x", [(source, {"READ_RESULT", "CLOSE"}), (source, {"READ_RESULT", "CLOSE"})])
        self.assert_errno("EINVAL", self.queue.send, self.sender, self.send_ep, self.receiver, b"x", [source])
        self.assert_errno("EINVAL", self.queue.send, self.sender, self.send_ep, self.receiver, b"x", [[[], {"READ_RESULT"}]])
        self.assert_errno("EINVAL", self.queue.send, self.sender, self.send_ep, self.receiver, b"x" * (self.queue.MAX_PAYLOAD + 1))
        self.assertEqual(self.sender.resolve(source, "TRANSFER").object_id, "transfer-me")
        self.assertEqual(self.queue.queued_messages, 0)

    def test_bounded_capacity_matrix_preserves_queue_until_all_outputs_fit(self):
        for payload_capacity in range(4):
            for handle_capacity in range(3):
                with self.subTest(payload_capacity=payload_capacity, handle_capacity=handle_capacity):
                    sender = HandleTable(max_slots=8)
                    receiver = HandleTable(max_slots=8)
                    send_ep = sender.install("send-endpoint", SEND)
                    recv_ep = receiver.install("receive-endpoint", RECEIVE)
                    first = sender.install("resource-1", {"TRANSFER", "READ_RESULT", "CLOSE"})
                    second = sender.install("resource-2", {"TRANSFER", "WAIT", "CLOSE"})
                    queue = IpcQueue()
                    queue.send(
                        sender,
                        send_ep,
                        receiver,
                        b"abc",
                        [(first, {"READ_RESULT", "CLOSE"}), (second, {"WAIT", "CLOSE"})],
                    )
                    fits = payload_capacity >= 3 and handle_capacity >= 2
                    if not fits:
                        error = self.assert_errno("ENOSPC", queue.receive, receiver, recv_ep, payload_capacity, handle_capacity)
                        self.assertEqual((error.required_payload, error.required_handles), (3, 2))
                        self.assertEqual((queue.queued_messages, queue.queued_bytes), (1, 3))
                        self.assert_errno("ESTALE", receiver.resolve, (1 << 32) | 1)
                        self.assert_errno("ESTALE", receiver.resolve, (1 << 32) | 2)
                    received = queue.receive(receiver, recv_ep, 3, 2)
                    self.assertEqual(received.payload, b"abc")
                    self.assertEqual(len(received.handles), 2)
                    self.assertEqual(queue.queued_messages, 0)

    def test_wrong_endpoint_right_stale_tokens_and_invalid_capacities_fail_closed(self):
        receive_only_in_sender = self.sender.install("receive-only", RECEIVE)
        send_only_in_receiver = self.receiver.install("send-only", SEND)
        self.assert_errno("EACCES", self.queue.send, self.sender, receive_only_in_sender, self.receiver, b"")
        self.assert_errno("EACCES", self.queue.receive, self.receiver, send_only_in_receiver, 0, 0)
        self.assert_errno("ESTALE", self.queue.receive, self.receiver, (99 << 32) | 1, 0, 0)
        self.assert_errno("EINVAL", self.queue.receive, self.receiver, self.recv_ep, -1, 0)
        self.assert_errno("EINVAL", self.queue.receive, self.receiver, self.recv_ep, 0, True)
        self.assert_errno("EAGAIN", self.queue.receive, self.receiver, self.recv_ep, 0, 0)

    def test_payload_byte_limit_and_aggregate_byte_limit(self):
        payload = b"x" * self.queue.MAX_PAYLOAD
        for _ in range(self.queue.MAX_MESSAGES):
            self.queue.send(self.sender, self.send_ep, self.receiver, payload)
        self.assertEqual(self.queue.queued_bytes, self.queue.MAX_QUEUED_BYTES)
        self.assert_errno("EAGAIN", self.queue.send, self.sender, self.send_ep, self.receiver, b"")


if __name__ == "__main__":
    unittest.main()
