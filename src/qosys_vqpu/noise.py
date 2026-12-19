"""Bounded stochastic Pauli-noise trajectories for G5 reference experiments.

This is a software noise model, not a device calibration or hardware claim.
The model applies a single-qubit depolarizing Pauli channel after H/X and a
two-qubit depolarizing Pauli channel after CX. Measurement noise is not modeled.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable

from .contract import ContractError, Operation, fields
from .simulator import _apply_cx, _apply_single


@dataclass(frozen=True)
class DepolarizingPauliNoise:
    single_qubit_probability: float
    two_qubit_probability: float

    def __post_init__(self) -> None:
        for name, probability in (
            ("single_qubit_probability", self.single_qubit_probability),
            ("two_qubit_probability", self.two_qubit_probability),
        ):
            if type(probability) not in (int, float):
                raise ContractError(f"{name} must be a finite number")
            if not 0.0 <= probability <= 1.0:
                raise ContractError(f"{name} must be in [0, 1]")
            if not math.isfinite(probability):
                raise ContractError(f"{name} must be a finite number")

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "DepolarizingPauliNoise":
        fields(
            value,
            {
                "model", "single_qubit_probability", "two_qubit_probability",
                "measurement_noise", "interpretation",
            },
            "noise profile",
        )
        if value.get("model") != "qosys.depolarizing_pauli_trajectory.v1":
            raise ContractError("unsupported noise model")
        if value.get("measurement_noise") != "NOT_MODELED":
            raise ContractError("measurement noise is not supported by this profile")
        if value.get("interpretation") != "stochastic Pauli trajectory simulation; not hardware calibration":
            raise ContractError("noise profile interpretation must be explicit")
        return cls(
            value.get("single_qubit_probability"),  # type: ignore[arg-type]
            value.get("two_qubit_probability"),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, float | str]:
        return {
            "model": "qosys.depolarizing_pauli_trajectory.v1",
            "single_qubit_probability": float(self.single_qubit_probability),
            "two_qubit_probability": float(self.two_qubit_probability),
            "measurement_noise": "NOT_MODELED",
            "interpretation": "stochastic Pauli trajectory simulation; not hardware calibration",
        }


class SimulationFault(RuntimeError):
    """Deterministic injected backend fault before the indexed operation."""

    def __init__(self, operation_index: int):
        self.operation_index = operation_index
        super().__init__(f"INJECTED_BACKEND_FAULT_BEFORE_OPERATION_{operation_index}")


def _apply_pauli(state: list[complex], qubit: int, gate: str) -> None:
    if gate == "X":
        _apply_single(state, qubit, ((0, 1), (1, 0)))
    elif gate == "Y":
        _apply_single(state, qubit, ((0, -1j), (1j, 0)))
    elif gate == "Z":
        _apply_single(state, qubit, ((1, 0), (0, -1)))
    else:
        raise ContractError(f"unsupported Pauli error: {gate!r}")


def _apply_single_noise(state: list[complex], qubit: int, probability: float, rng: random.Random) -> None:
    if rng.random() < probability:
        _apply_pauli(state, qubit, ("X", "Y", "Z")[rng.randrange(3)])


def _apply_two_qubit_noise(
    state: list[complex], first: int, second: int, probability: float, rng: random.Random
) -> None:
    if rng.random() < probability:
        # 0 is II; the other 15 pairs are equiprobable conditional on an error.
        code = rng.randrange(1, 16)
        paulis = ("I", "X", "Y", "Z")
        first_pauli, second_pauli = paulis[code >> 2], paulis[code & 0b11]
        if first_pauli != "I":
            _apply_pauli(state, first, first_pauli)
        if second_pauli != "I":
            _apply_pauli(state, second, second_pauli)


def _noisy_trajectory(
    qubits: int,
    operations: Iterable[Operation],
    noise: DepolarizingPauliNoise,
    noise_rng: random.Random,
    fault_at_operation: int | None,
) -> list[complex]:
    state = [0j] * (1 << qubits)
    state[0] = 1 + 0j
    inv_sqrt_2 = 1 / math.sqrt(2)
    h_matrix = ((inv_sqrt_2, inv_sqrt_2), (inv_sqrt_2, -inv_sqrt_2))
    x_matrix = ((0, 1), (1, 0))

    for index, operation in enumerate(operations):
        if fault_at_operation == index:
            raise SimulationFault(index)
        if operation.gate == "H":
            qubit = operation.targets[0]
            _apply_single(state, qubit, h_matrix)
            _apply_single_noise(state, qubit, noise.single_qubit_probability, noise_rng)
        elif operation.gate == "X":
            qubit = operation.targets[0]
            _apply_single(state, qubit, x_matrix)
            _apply_single_noise(state, qubit, noise.single_qubit_probability, noise_rng)
        elif operation.gate == "CX":
            control, target = operation.targets
            _apply_cx(state, control, target)
            _apply_two_qubit_noise(
                state, control, target, noise.two_qubit_probability, noise_rng
            )
        elif operation.gate != "MEASURE_ALL":
            raise ContractError(f"unimplemented gate: {operation.gate}")

    norm = sum(abs(amplitude) ** 2 for amplitude in state)
    if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError(f"noisy trajectory normalization failed: {norm}")
    return state


def sample_noisy_counts(
    qubits: int,
    operations: tuple[Operation, ...],
    shots: int,
    noise: DepolarizingPauliNoise,
    *,
    noise_seed: int,
    measurement_seed: int,
    fault_at_operation: int | None = None,
) -> dict[str, int]:
    """Run one independently noise-sampled circuit trajectory per shot.

    The distinct PRNG streams make circuit noise and readout sampling
    independently replayable. A fault is injected before the same operation
    on the first trajectory and aborts the request without partial counts.
    """
    if type(qubits) is not int or not 1 <= qubits <= 12:
        raise ContractError("qubits must be in 1..12")
    if type(shots) is not int or not 1 <= shots <= 100_000:
        raise ContractError("noisy trajectory shots must be in 1..100000")
    if not operations or operations[-1].gate != "MEASURE_ALL":
        raise ContractError("program must end with MEASURE_ALL")
    if any(operation.gate == "MEASURE_ALL" for operation in operations[:-1]):
        raise ContractError("mid-circuit measurement is unsupported")
    if any(target >= qubits for operation in operations for target in operation.targets):
        raise ContractError("operation addresses a qubit outside the request")
    amplitude_update_budget = shots * max(1, len(operations)) * (1 << qubits)
    if amplitude_update_budget > 20_000_000:
        raise ContractError("noisy trajectory work exceeds the 20000000 amplitude-update bound")
    if type(noise_seed) is not int or not 0 <= noise_seed <= (1 << 64) - 1:
        raise ContractError("noise_seed must be an unsigned 64-bit integer")
    if type(measurement_seed) is not int or not 0 <= measurement_seed <= (1 << 64) - 1:
        raise ContractError("measurement_seed must be an unsigned 64-bit integer")
    if fault_at_operation is not None and (
        type(fault_at_operation) is not int or not 0 <= fault_at_operation < len(operations)
    ):
        raise ContractError("fault_at_operation must index an operation")

    noise_rng = random.Random(noise_seed)
    measurement_rng = random.Random(measurement_seed)
    counts: dict[str, int] = {}
    for _ in range(shots):
        state = _noisy_trajectory(
            qubits, operations, noise, noise_rng, fault_at_operation
        )
        probabilities = [abs(amplitude) ** 2 for amplitude in state]
        draw = measurement_rng.random()
        cumulative = 0.0
        outcome = len(probabilities) - 1
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if draw < cumulative:
                outcome = index
                break
        bitstring = format(outcome, f"0{qubits}b")
        counts[bitstring] = (counts[bitstring] if bitstring in counts else 0) + 1
    return dict(sorted(counts.items()))
