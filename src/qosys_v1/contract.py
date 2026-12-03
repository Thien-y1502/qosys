"""Versioned execution-contract objects for qosys.exec.v1 (G7.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from qosys_vqpu.contract import ContractError

CONTRACT_VERSION = "qosys.exec.v1"
RESULT_VERSION = "qosys.exec.result.v1"

SINGLE_QUBIT_GATES = frozenset({"H", "X"})
PARAMETRIC_GATES = frozenset({"RX", "RY", "RZ"})
TWO_QUBIT_GATES = frozenset({"CX", "CZ", "SWAP"})
SUPPORTED_GATES = SINGLE_QUBIT_GATES | PARAMETRIC_GATES | TWO_QUBIT_GATES | frozenset({"MEASURE_ALL"})
PAULI_OPERATORS = frozenset({"I", "X", "Y", "Z"})


def integer(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ContractError(f"{name} must be an integer without coercion")
    return value


def finite_float(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ContractError(f"{name} must be a finite number without coercion")
    try:
        numeric = float(value)
    except (OverflowError, ValueError) as exc:
        raise ContractError(f"{name} must be finite and within float range") from exc
    if not math.isfinite(numeric):
        raise ContractError(f"{name} must be finite (NaN/Inf rejected)")
    return numeric


def fields(value: Any, allowed: set[str], name: str) -> None:
    if not isinstance(value, dict):
        raise ContractError(f"{name} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ContractError(f"unsupported {name} fields: {sorted(unknown)}")


def _validate_trimmed_id(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{name} must be a string")
    if value != value.strip():
        raise ContractError(f"{name} must not have leading or trailing whitespace")
    if not value or len(value) > 128 or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ContractError(f"{name} must contain 1..128 non-control characters")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ContractError(f"{name} must contain valid Unicode scalar values") from exc
    return value


@dataclass(frozen=True)
class OperationV1:
    gate: str
    targets: tuple[int, ...]
    params: tuple[float, ...] = ()
    measurement_map: tuple[int, ...] | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OperationV1":
        if not isinstance(value, dict):
            raise ContractError("operation must be an object")
        raw_gate = value.get("gate", "")
        if not isinstance(raw_gate, str):
            raise ContractError("gate must be a string")
        gate = raw_gate
        if gate not in SUPPORTED_GATES:
            raise ContractError(f"unsupported gate: {gate!r}")

        if gate in PARAMETRIC_GATES:
            fields(value, {"gate", "targets", "params"}, "operation")
        elif gate == "MEASURE_ALL":
            fields(value, {"gate", "targets", "measurement_map"}, "operation")
        else:
            fields(value, {"gate", "targets"}, "operation")

        if "targets" not in value or not isinstance(value["targets"], list):
            raise ContractError("targets must be an array")
        targets = tuple(integer(q, "targets") for q in value["targets"])

        expected_targets = 0 if gate == "MEASURE_ALL" else (2 if gate in TWO_QUBIT_GATES else 1)
        if len(targets) != expected_targets:
            raise ContractError(f"{gate} requires {expected_targets} target(s)")
        if any(q < 0 for q in targets):
            raise ContractError("targets qubit indices must be non-negative")
        if len(set(targets)) != len(targets):
            raise ContractError(f"{gate} targets must be distinct")

        params: tuple[float, ...] = ()
        if gate in PARAMETRIC_GATES:
            if "params" not in value or not isinstance(value["params"], list):
                raise ContractError(f"{gate} requires params array")
            raw_params = value["params"]
            if len(raw_params) != 1:
                raise ContractError(f"{gate} requires exactly 1 parameter")
            params = (finite_float(raw_params[0], "params"),)

        measurement_map: tuple[int, ...] | None = None
        if gate == "MEASURE_ALL" and "measurement_map" in value:
            raw_map = value["measurement_map"]
            if not isinstance(raw_map, list) or not raw_map:
                raise ContractError("measurement_map must be a non-empty array")
            parsed_map = tuple(integer(q, "measurement_map") for q in raw_map)
            if any(q < 0 for q in parsed_map):
                raise ContractError("measurement_map entries must be non-negative")
            measurement_map = parsed_map

        return cls(gate=gate, targets=targets, params=params, measurement_map=measurement_map)


@dataclass(frozen=True)
class ExecutionRequestV1:
    request_id: str
    backend: str
    qubits: int
    shots: int
    seed: int
    operations: tuple[OperationV1, ...]
    require_physical_qpu: bool
    observables: tuple[str, ...] = ()
    transformations: tuple[str, ...] = ()

    @property
    def has_measure_all(self) -> bool:
        return bool(self.operations) and self.operations[-1].gate == "MEASURE_ALL"

    @property
    def measurement_map(self) -> tuple[int, ...] | None:
        if self.has_measure_all:
            return self.operations[-1].measurement_map
        return None

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        allow_physical_qpu: bool = False,
    ) -> "ExecutionRequestV1":
        fields(
            value,
            {
                "contract_version",
                "request_id",
                "backend",
                "qubits",
                "shots",
                "seed",
                "requirements",
                "program",
                "observables",
                "transformations",
            },
            "request",
        )
        if value.get("contract_version") != CONTRACT_VERSION:
            raise ContractError("unsupported or missing contract_version")

        request_id = _validate_trimmed_id(value.get("request_id"), "request_id")
        backend = _validate_trimmed_id(value.get("backend"), "backend")

        qubits = integer(value.get("qubits"), "qubits")
        if not 1 <= qubits <= 12:
            raise ContractError("qubits must be in 1..12")

        shots = integer(value.get("shots"), "shots")
        if not 1 <= shots <= 1_000_000:
            raise ContractError("shots must be in 1..1000000")

        seed = integer(value.get("seed"), "seed")
        if not 0 <= seed <= (1 << 64) - 1:
            raise ContractError("seed must be an unsigned 64-bit integer")

        requirements = value.get("requirements")
        fields(requirements, {"physical_qpu"}, "requirements")
        if "physical_qpu" not in requirements:
            raise ContractError("requirements must include physical_qpu")
        require_physical_qpu = requirements["physical_qpu"]
        if type(require_physical_qpu) is not bool:
            raise ContractError("physical_qpu must be a boolean")
        if require_physical_qpu and not allow_physical_qpu:
            raise ContractError(
                "physical_qpu=true cannot be satisfied by virtual or emulated backends; refusing semantic downgrade"
            )

        program = value.get("program")
        if not isinstance(program, list) or not 1 <= len(program) <= 10000:
            raise ContractError("program must be an array of 1..10000 operations")
        operations = tuple(OperationV1.from_dict(op) for op in program)

        if any(op.gate == "MEASURE_ALL" for op in operations[:-1]):
            raise ContractError("mid-circuit measurement is unsupported")

        for op in operations:
            if any(q >= qubits for q in op.targets):
                raise ContractError("targets address a qubit outside the request")
            if op.measurement_map is not None:
                if len(op.measurement_map) != qubits or sorted(op.measurement_map) != list(range(qubits)):
                    raise ContractError("measurement_map must be a permutation of 0..qubits-1")

        observables: tuple[str, ...] = ()
        if "observables" in value:
            raw_obs = value["observables"]
            if not isinstance(raw_obs, list) or not 1 <= len(raw_obs) <= 1024:
                raise ContractError("observables must be a non-empty array of 1..1024 Pauli strings")
            parsed_obs: list[str] = []
            for item in raw_obs:
                if not isinstance(item, str):
                    raise ContractError("observables entries must be strings")
                if len(item) != qubits:
                    raise ContractError(f"observables entry {item!r} must have length {qubits}")
                if any(ch not in PAULI_OPERATORS for ch in item):
                    raise ContractError(f"observables entry {item!r} contains invalid Pauli character")
                parsed_obs.append(item)
            observables = tuple(parsed_obs)

        if operations[-1].gate != "MEASURE_ALL" and not observables:
            raise ContractError("program must end with MEASURE_ALL or request non-empty observables")

        transformations: tuple[str, ...] = ()
        if "transformations" in value:
            raw_trans = value["transformations"]
            if not isinstance(raw_trans, list) or len(raw_trans) > 1024:
                raise ContractError("transformations must be an array of at most 1024 strings")
            parsed_trans: list[str] = []
            for item in raw_trans:
                if not isinstance(item, str) or not item.strip() or len(item) > 512:
                    raise ContractError("transformations entries must be non-empty non-whitespace strings of at most 512 chars")
                parsed_trans.append(item)
            transformations = tuple(parsed_trans)

        return cls(
            request_id=request_id,
            backend=backend,
            qubits=qubits,
            shots=shots,
            seed=seed,
            operations=operations,
            require_physical_qpu=require_physical_qpu,
            observables=observables,
            transformations=transformations,
        )
