"""Executable Python reference semantics for the frozen qosys.sys.v0 handle/IPC slice.

This is a conformance model for G5/G6 design work, not a kernel syscall
implementation, privilege boundary, scheduler, or concurrency proof.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable


U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1
VALID_RIGHTS = frozenset(
    {"SEND", "RECEIVE", "WAIT", "CANCEL", "READ_RESULT", "TRANSFER", "CLOSE"}
)
RIGHT_BITS = {
    "SEND": 1,
    "RECEIVE": 2,
    "WAIT": 4,
    "CANCEL": 8,
    "READ_RESULT": 16,
    "TRANSFER": 32,
    "CLOSE": 64,
}
KNOWN_RIGHT_MASK = sum(RIGHT_BITS.values())


class SyscallError(RuntimeError):
    def __init__(self, errno: str, *, required_payload: int = 0, required_handles: int = 0):
        self.errno = errno
        self.required_payload = required_payload
        self.required_handles = required_handles
        super().__init__(errno)


def rights_from_mask(mask: int) -> frozenset[str]:
    if type(mask) is not int or not 0 <= mask <= U32_MAX or mask & ~KNOWN_RIGHT_MASK:
        raise SyscallError("EINVAL")
    rights = frozenset(right for right, bit in RIGHT_BITS.items() if mask & bit)
    if "CLOSE" not in rights:
        raise SyscallError("EINVAL")
    return rights


def rights_to_mask(rights: Iterable[str]) -> int:
    normalized = HandleTable._normalize_rights(rights)
    if "CLOSE" not in normalized:
        raise SyscallError("EINVAL")
    return sum(RIGHT_BITS[right] for right in normalized)


@dataclass(frozen=True)
class HandleEntry:
    object_id: str
    rights: frozenset[str]
    pending_delivery: bool = False


@dataclass(frozen=True)
class ReceivedMessage:
    payload: bytes
    handles: tuple[int, ...]


class HandleTable:
    """Process-local slot/generation table; rights are only in table entries."""

    def __init__(self, max_slots: int = 1024):
        if type(max_slots) is not int or not 1 <= max_slots <= U32_MAX:
            raise ValueError("max_slots must be in 1..2^32-1")
        self.max_slots = max_slots
        self.entries: dict[int, HandleEntry] = {}
        self.next_generation: dict[int, int] = {}
        self.retired_slots: set[int] = set()

    @staticmethod
    def _encode(slot: int, generation: int) -> int:
        return (generation << 32) | slot

    @staticmethod
    def _decode(token: int) -> tuple[int, int]:
        if type(token) is not int or not 0 <= token <= U64_MAX:
            raise SyscallError("EINVAL")
        return token & U32_MAX, token >> 32

    def _reserve(self, count: int) -> list[tuple[int, int]]:
        if type(count) is not int or count < 0:
            raise SyscallError("EINVAL")
        if count == 0:
            return []
        occupied = {token & U32_MAX for token in self.entries}
        reservations: list[tuple[int, int]] = []
        for slot in range(self.max_slots):
            if slot in occupied or slot in self.retired_slots:
                continue
            generation = self.next_generation.get(slot, 1)
            if not 1 <= generation <= U32_MAX:
                self.retired_slots.add(slot)
                continue
            reservations.append((slot, generation))
            if len(reservations) == count:
                return reservations
        raise SyscallError("ENOSPC")

    def _commit(self, reservations: list[tuple[int, int]], entries: list[HandleEntry]) -> tuple[int, ...]:
        if len(reservations) != len(entries):
            raise RuntimeError("reservation/entry count mismatch")
        tokens = []
        for (slot, generation), entry in zip(reservations, entries, strict=True):
            token = self._encode(slot, generation)
            self.entries[token] = entry
            self.next_generation[slot] = generation
            tokens.append(token)
        return tuple(tokens)

    @staticmethod
    def _normalize_rights(rights: Iterable[str]) -> frozenset[str]:
        if isinstance(rights, (str, bytes)):
            raise SyscallError("EINVAL")
        try:
            normalized = frozenset(rights)
        except TypeError as error:
            raise SyscallError("EINVAL") from error
        if any(not isinstance(right, str) or right not in VALID_RIGHTS for right in normalized):
            raise SyscallError("EINVAL")
        return normalized

    def install(self, object_id: str, rights: Iterable[str]) -> int:
        if not isinstance(object_id, str) or not object_id:
            raise SyscallError("EINVAL")
        rights_set = self._normalize_rights(rights)
        if "CLOSE" not in rights_set:
            raise SyscallError("EINVAL")
        reservation = self._reserve(1)
        return self._commit(reservation, [HandleEntry(object_id, rights_set)])[0]

    def resolve(self, token: int, required_right: str | None = None) -> HandleEntry:
        slot, generation = self._decode(token)
        entry = self.entries.get(token)
        if generation == 0 or slot >= self.max_slots or entry is None:
            raise SyscallError("ESTALE")
        if entry.pending_delivery:
            raise SyscallError("ESTALE")
        if required_right is not None and required_right not in entry.rights:
            raise SyscallError("EACCES")
        return entry

    def close(self, token: int) -> None:
        entry = self.resolve(token, "CLOSE")
        del entry  # Resolve and rights-check before revoking the table entry.
        self._revoke(token)

    def _revoke(self, token: int) -> HandleEntry:
        entry = self.entries.pop(token)
        slot, generation = self._decode(token)
        if generation == U32_MAX:
            self.retired_slots.add(slot)
            self.next_generation.pop(slot, None)
        else:
            self.next_generation[slot] = generation + 1
        return entry

    def transfer(self, token: int, target: "HandleTable", rights_subset: Iterable[str]) -> int:
        source = self.resolve(token, "TRANSFER")
        subset = self._normalize_rights(rights_subset)
        if "CLOSE" not in subset:
            raise SyscallError("EINVAL")
        if not subset.issubset(source.rights):
            raise SyscallError("EACCES")
        reservation = target._reserve(1)
        new_token = target._commit(
            reservation, [HandleEntry(source.object_id, subset)]
        )[0]
        self._revoke(token)
        return new_token


@dataclass(frozen=True)
class _Transfer:
    source_token: int
    rights_subset: frozenset[str]
    object_id: str


@dataclass(frozen=True)
class _Message:
    payload: bytes
    pending_tokens: tuple[int, ...]


class IpcQueue:
    """One-way bounded queue implementing the qosys.sys.v0 send/receive rules."""

    MAX_PAYLOAD = 1_048_576
    MAX_HANDLES = 16
    MAX_MESSAGES = 4
    MAX_QUEUED_BYTES = 4_194_304

    def __init__(self):
        self._messages: deque[_Message] = deque()
        self._queued_bytes = 0

    def send(
        self,
        sender: HandleTable,
        send_endpoint: int,
        receiver: HandleTable,
        payload: bytes,
        transfers: Iterable[tuple[int, Iterable[str]]] = (),
    ) -> None:
        sender.resolve(send_endpoint, "SEND")
        if not isinstance(payload, bytes):
            raise SyscallError("EINVAL")
        if len(payload) > self.MAX_PAYLOAD:
            raise SyscallError("EINVAL")
        if isinstance(transfers, (str, bytes)):
            raise SyscallError("EINVAL")
        try:
            transfer_items = list(transfers)
        except TypeError as error:
            raise SyscallError("EINVAL") from error
        if len(transfer_items) > self.MAX_HANDLES:
            raise SyscallError("EINVAL")
        if len(self._messages) >= self.MAX_MESSAGES or self._queued_bytes + len(payload) > self.MAX_QUEUED_BYTES:
            raise SyscallError("EAGAIN")

        validated: list[_Transfer] = []
        seen_tokens: set[int] = set()
        for item in transfer_items:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise SyscallError("EINVAL")
            token, rights = item
            # Decode and validate before set membership, so malformed/unhashable
            # caller values consistently map to the ABI's EINVAL/ESTALE errors.
            entry = sender.resolve(token, "TRANSFER")
            if token in seen_tokens:
                raise SyscallError("EINVAL")
            seen_tokens.add(token)
            subset = sender._normalize_rights(rights)
            if "CLOSE" not in subset:
                raise SyscallError("EINVAL")
            if not subset.issubset(entry.rights):
                raise SyscallError("EACCES")
            validated.append(_Transfer(token, subset, entry.object_id))

        reservations = receiver._reserve(len(validated))
        pending_entries = [
            HandleEntry(item.object_id, item.rights_subset, pending_delivery=True)
            for item in validated
        ]
        pending_tokens = receiver._commit(reservations, pending_entries)

        # All fallible checks are complete. Commit source revocation and queue
        # publication together; pending receiver handles are not resolvable
        # until a successful receive exposes their tokens.
        for item in validated:
            sender._revoke(item.source_token)
        self._messages.append(_Message(bytes(payload), pending_tokens))
        self._queued_bytes += len(payload)

    def receive(
        self,
        receiver: HandleTable,
        receive_endpoint: int,
        payload_capacity: int,
        handle_capacity: int,
    ) -> ReceivedMessage:
        receiver.resolve(receive_endpoint, "RECEIVE")
        if (
            type(payload_capacity) is not int
            or type(handle_capacity) is not int
            or payload_capacity < 0
            or handle_capacity < 0
        ):
            raise SyscallError("EINVAL")
        if not self._messages:
            raise SyscallError("EAGAIN")
        message = self._messages[0]
        if payload_capacity < len(message.payload) or handle_capacity < len(message.pending_tokens):
            raise SyscallError(
                "ENOSPC",
                required_payload=len(message.payload),
                required_handles=len(message.pending_tokens),
            )
        for token in message.pending_tokens:
            pending = receiver.entries.get(token)
            if pending is None or not pending.pending_delivery:
                raise RuntimeError("queued IPC handle reservation is inconsistent")
        for token in message.pending_tokens:
            pending = receiver.entries[token]
            receiver.entries[token] = HandleEntry(pending.object_id, pending.rights)
        self._messages.popleft()
        self._queued_bytes -= len(message.payload)
        return ReceivedMessage(message.payload, message.pending_tokens)

    @property
    def queued_messages(self) -> int:
        return len(self._messages)

    @property
    def queued_bytes(self) -> int:
        return self._queued_bytes
