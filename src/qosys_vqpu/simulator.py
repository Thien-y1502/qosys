"""Small exact state-vector backend for deterministic G2 contract tests."""

from __future__ import annotations

import math
import random
from collections import Counter

from .contract import ContractError, Operation


def _apply_single(state: list[complex], qubit: int, matrix: tuple[tuple[complex, complex], ...]) -> None:
    mask = 1 << qubit
    for base in range(len(state)):
        if base & mask:
            continue
        high = base | mask
        a0, a1 = state[base], state[high]
        state[base] = matrix[0][0] * a0 + matrix[0][1] * a1
        state[high] = matrix[1][0] * a0 + matrix[1][1] * a1


def _apply_cx(state: list[complex], control: int, target: int) -> None:
    control_mask = 1 << control
    target_mask = 1 << target
    for base in range(len(state)):
        if not (base & control_mask) or (base & target_mask):
            continue
        high = base | target_mask
        state[base], state[high] = state[high], state[base]


def execute_statevector(qubits: int, operations: tuple[Operation, ...]) -> list[complex]:
    state = [0j] * (1 << qubits)
    state[0] = 1 + 0j
    inv_sqrt_2 = 1 / math.sqrt(2)
    h_matrix = ((inv_sqrt_2, inv_sqrt_2), (inv_sqrt_2, -inv_sqrt_2))
    x_matrix = ((0, 1), (1, 0))
    for operation in operations:
        if operation.gate == "H":
            _apply_single(state, operation.targets[0], h_matrix)
        elif operation.gate == "X":
            _apply_single(state, operation.targets[0], x_matrix)
        elif operation.gate == "CX":
            _apply_cx(state, operation.targets[0], operation.targets[1])
        elif operation.gate == "MEASURE_ALL":
            continue
        else:
            raise ContractError(f"unimplemented gate: {operation.gate}")
    norm = sum(abs(amplitude) ** 2 for amplitude in state)
    if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError(f"state normalization failed: {norm}")
    return state


def sample_counts(state: list[complex], qubits: int, shots: int, seed: int) -> dict[str, int]:
    probabilities = [abs(amplitude) ** 2 for amplitude in state]
    cumulative: list[float] = []
    total = 0.0
    for probability in probabilities:
        total += probability
        cumulative.append(total)
    cumulative[-1] = 1.0
    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    for _ in range(shots):
        draw = rng.random()
        outcome = next(i for i, boundary in enumerate(cumulative) if draw < boundary)
        counts[format(outcome, f"0{qubits}b")] += 1
    return dict(sorted(counts.items()))
