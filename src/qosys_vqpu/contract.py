"""Versioned execution-contract objects for the G2 virtual-QPU path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CONTRACT_VERSION = "qosys.exec.v0"


class ContractError(ValueError):
    """Raised when a request cannot be executed without changing its semantics."""


def integer(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ContractError(f"{name} must be an integer without coercion")
    return value


def fields(value: Any, allowed: set[str], name: str) -> None:
    if not isinstance(value, dict):
        raise ContractError(f"{name} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ContractError(f"unsupported {name} fields: {sorted(unknown)}")


@dataclass(frozen=True)
class Operation:
    gate: str
    targets: tuple[int, ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Operation":
        fields(value, {"gate", "targets"}, "operation")
        gate = value.get("gate", "")
        if not isinstance(gate, str):
            raise ContractError("gate must be a string")
        gate = gate.upper()
        raw_targets = value.get("targets", [])
        if not isinstance(raw_targets, list):
            raise ContractError("targets must be an array")
        targets = tuple(integer(q, "target") for q in raw_targets)
        if gate not in {"H", "X", "CX", "MEASURE_ALL"}:
            raise ContractError(f"unsupported gate: {gate!r}")
        expected = 0 if gate == "MEASURE_ALL" else (2 if gate == "CX" else 1)
        if len(targets) != expected:
            raise ContractError(f"{gate} requires {expected} target(s)")
        if any(q < 0 for q in targets):
            raise ContractError("qubit indices must be non-negative")
        if len(set(targets)) != len(targets):
            raise ContractError(f"{gate} targets must be distinct")
        return cls(gate=gate, targets=targets)


@dataclass(frozen=True)
class ExecutionRequest:
    request_id: str
    backend: str
    qubits: int
    shots: int
    seed: int
    operations: tuple[Operation, ...]
    require_physical_qpu: bool

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ExecutionRequest":
        fields(value, {"contract_version", "request_id", "backend", "qubits", "shots", "seed", "requirements", "program"}, "request")
        if value.get("contract_version") != CONTRACT_VERSION:
            raise ContractError("unsupported or missing contract_version")
        request_id = value.get("request_id", "")
        backend = value.get("backend", "")
        if not isinstance(request_id, str) or not isinstance(backend, str):
            raise ContractError("request_id and backend must be strings")
        if request_id != request_id.strip():
            raise ContractError("request_id must not have leading or trailing whitespace")
        if not request_id or len(request_id) > 128 or any(ord(char) < 32 or ord(char) == 127 for char in request_id):
            raise ContractError("request_id must contain 1..128 non-control characters")
        try:
            request_id.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ContractError("request_id must contain valid Unicode scalar values") from error
        for req_field in ("qubits", "shots", "seed"):
            if req_field not in value:
                raise ContractError(f"{req_field} is required")
        qubits = integer(value["qubits"], "qubits")
        shots = integer(value["shots"], "shots")
        seed = integer(value["seed"], "seed")
        if not 0 <= seed <= (1 << 64) - 1:
            raise ContractError("seed must be an unsigned 64-bit integer")
        requirements = value.get("requirements", {})
        fields(requirements, {"physical_qpu"}, "requirements")
        require_physical_qpu = requirements["physical_qpu"] if "physical_qpu" in requirements else False
        if type(require_physical_qpu) is not bool:
            raise ContractError("physical_qpu must be a boolean")
        program = value.get("program", [])
        if not isinstance(program, list) or len(program) > 10000:
            raise ContractError("program must be an array of at most 10000 operations")
        operations = tuple(Operation.from_dict(op) for op in program)

        if backend != "vqpu.local":
            raise ContractError(f"unsupported backend: {backend!r}")
        if not 1 <= qubits <= 12:
            raise ContractError("virtual backend supports 1..12 qubits")
        if not 1 <= shots <= 1_000_000:
            raise ContractError("shots must be in 1..1000000")
        if not operations or operations[-1].gate != "MEASURE_ALL":
            raise ContractError("program must end with MEASURE_ALL")
        if any(op.gate == "MEASURE_ALL" for op in operations[:-1]):
            raise ContractError("mid-circuit measurement is unsupported")
        used = [q for op in operations for q in op.targets]
        if used and max(used) >= qubits:
            raise ContractError("operation addresses a qubit outside the request")
        if require_physical_qpu:
            raise ContractError(
                "physical_qpu=true cannot be satisfied by vqpu.local; refusing semantic downgrade"
            )
        return cls(
            request_id=request_id,
            backend=backend,
            qubits=qubits,
            shots=shots,
            seed=seed,
            operations=operations,
            require_physical_qpu=require_physical_qpu,
        )
