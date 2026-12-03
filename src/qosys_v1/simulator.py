"""Exact statevector and multi-basis Pauli observable kernels for qosys.exec.v1 (G7.5).

Qubit and bitstring ordering convention:
- Statevector index bit `q` (`mask = 1 << q`) corresponds to qubit `q` (qubit 0 is LSB).
- Output computational-basis bitstrings use MSB-first format `format(idx, f"0{qubits}b")`,
  where index `0` of the string corresponds to qubit `qubits - 1` and index `-1` to qubit `0`.
- Pauli observable strings match the same MSB-first convention: `obs[qubits - 1 - q]` acts on qubit `q`.
"""

from __future__ import annotations

import cmath
import hashlib
import math
import random
from bisect import bisect_right
from collections import Counter

from .contract import ContractError, OperationV1


def _apply_single(
    state: list[complex],
    qubit: int,
    matrix: tuple[tuple[complex, complex], tuple[complex, complex]],
) -> None:
    mask = 1 << qubit
    m00, m01 = matrix[0]
    m10, m11 = matrix[1]
    for base in range(len(state)):
        if base & mask:
            continue
        high = base | mask
        a0 = state[base]
        a1 = state[high]
        state[base] = m00 * a0 + m01 * a1
        state[high] = m10 * a0 + m11 * a1


def _apply_cx(state: list[complex], control: int, target: int) -> None:
    control_mask = 1 << control
    target_mask = 1 << target
    for base in range(len(state)):
        if not (base & control_mask) or (base & target_mask):
            continue
        high = base | target_mask
        state[base], state[high] = state[high], state[base]


def _apply_cz(state: list[complex], q0: int, q1: int) -> None:
    m0 = 1 << q0
    m1 = 1 << q1
    both = m0 | m1
    for idx in range(len(state)):
        if (idx & both) == both:
            state[idx] = -state[idx]


def _apply_swap(state: list[complex], q0: int, q1: int) -> None:
    m0 = 1 << q0
    m1 = 1 << q1
    flip = m0 | m1
    for idx in range(len(state)):
        if (idx & m0) == 0 and (idx & m1) != 0:
            other = idx ^ flip
            state[idx], state[other] = state[other], state[idx]


def execute_statevector(qubits: int, operations: tuple[OperationV1, ...]) -> list[complex]:
    state: list[complex] = [0.0 + 0.0j] * (1 << qubits)
    state[0] = 1.0 + 0.0j

    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    h_matrix = ((inv_sqrt_2 + 0j, inv_sqrt_2 + 0j), (inv_sqrt_2 + 0j, -inv_sqrt_2 + 0j))
    x_matrix = ((0.0 + 0j, 1.0 + 0j), (1.0 + 0j, 0.0 + 0j))

    for operation in operations:
        gate = operation.gate
        if gate == "H":
            _apply_single(state, operation.targets[0], h_matrix)
        elif gate == "X":
            _apply_single(state, operation.targets[0], x_matrix)
        elif gate == "RX":
            theta = operation.params[0]
            c = math.cos(0.5 * theta)
            s = math.sin(0.5 * theta)
            _apply_single(state, operation.targets[0], ((c + 0j, -1j * s), (-1j * s, c + 0j)))
        elif gate == "RY":
            theta = operation.params[0]
            c = math.cos(0.5 * theta)
            s = math.sin(0.5 * theta)
            _apply_single(state, operation.targets[0], ((c + 0j, -s + 0j), (s + 0j, c + 0j)))
        elif gate == "RZ":
            theta = operation.params[0]
            _apply_single(
                state,
                operation.targets[0],
                ((cmath.exp(-0.5j * theta), 0j), (0j, cmath.exp(0.5j * theta))),
            )
        elif gate == "CX":
            _apply_cx(state, operation.targets[0], operation.targets[1])
        elif gate == "CZ":
            _apply_cz(state, operation.targets[0], operation.targets[1])
        elif gate == "SWAP":
            _apply_swap(state, operation.targets[0], operation.targets[1])
        elif gate == "MEASURE_ALL":
            continue
        else:
            raise ContractError(f"unimplemented gate: {gate}")

    norm = sum(abs(amp) ** 2 for amp in state)
    if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError(f"state normalization failed: {norm}")
    return state


def _remap_index(idx: int, measurement_map: tuple[int, ...] | None) -> int:
    if measurement_map is None:
        return idx
    remapped = 0
    for c_bit, q_idx in enumerate(measurement_map):
        if (idx >> q_idx) & 1:
            remapped |= 1 << c_bit
    return remapped


def compute_exact_probabilities(
    state: list[complex],
    qubits: int,
    *,
    measurement_map: tuple[int, ...] | None = None,
) -> dict[str, float]:
    probs: dict[str, float] = {}
    for idx, amp in enumerate(state):
        prob = abs(amp) ** 2
        if prob > 1e-15:
            out_idx = _remap_index(idx, measurement_map)
            probs[format(out_idx, f"0{qubits}b")] = min(1.0, prob)
    return dict(sorted(probs.items()))


def sample_counts(
    state: list[complex],
    qubits: int,
    shots: int,
    seed: int,
    *,
    measurement_map: tuple[int, ...] | None = None,
) -> dict[str, int]:
    probabilities = [abs(amp) ** 2 for amp in state]
    cumulative: list[float] = []
    total = 0.0
    for prob in probabilities:
        total += prob
        cumulative.append(total)
    cumulative[-1] = 1.0
    max_idx = len(cumulative) - 1

    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    for _ in range(shots):
        draw = rng.random()
        outcome = min(bisect_right(cumulative, draw), max_idx)
        out_idx = _remap_index(outcome, measurement_map)
        counts[format(out_idx, f"0{qubits}b")] += 1
    return dict(sorted(counts.items()))


def exact_pauli_expectation(state: list[complex], qubits: int, observable: str) -> float:
    if len(observable) != qubits:
        raise ContractError(f"observable {observable!r} length must match qubits={qubits}")

    p_state = list(state)
    for q in range(qubits):
        pauli = observable[qubits - 1 - q]
        mask = 1 << q
        if pauli == "I":
            continue
        if pauli == "Z":
            for idx in range(len(p_state)):
                if idx & mask:
                    p_state[idx] = -p_state[idx]
        elif pauli == "X":
            for base in range(len(p_state)):
                if not (base & mask):
                    high = base | mask
                    p_state[base], p_state[high] = p_state[high], p_state[base]
        elif pauli == "Y":
            for base in range(len(p_state)):
                if not (base & mask):
                    high = base | mask
                    a0, a1 = p_state[base], p_state[high]
                    p_state[base] = -1j * a1
                    p_state[high] = 1j * a0
        else:
            raise ContractError(f"invalid Pauli operator {pauli!r} in {observable!r}")

    inner = sum(state[i].conjugate() * p_state[i] for i in range(len(state)))
    if abs(inner.imag) > 1e-12:
        raise RuntimeError(f"Hermitian observable {observable!r} produced non-real expectation {inner}")
    real_val = inner.real
    if abs(real_val) > 1.0 + 1e-12:
        raise RuntimeError(f"Pauli expectation out of bounds [-1, 1]: {real_val}")
    return max(-1.0, min(1.0, real_val))


def sample_observable_counts(
    state: list[complex],
    qubits: int,
    observable: str,
    shots: int,
    seed: int,
) -> dict[str, int]:
    rot = list(state)
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    h_matrix = ((inv_sqrt_2 + 0j, inv_sqrt_2 + 0j), (inv_sqrt_2 + 0j, -inv_sqrt_2 + 0j))
    sdg_matrix = ((1.0 + 0j, 0j), (0j, -1j))

    for q in range(qubits):
        pauli = observable[qubits - 1 - q]
        if pauli in {"I", "Z"}:
            continue
        if pauli == "X":
            _apply_single(rot, q, h_matrix)
        elif pauli == "Y":
            _apply_single(rot, q, sdg_matrix)
            _apply_single(rot, q, h_matrix)
        else:
            raise ContractError(f"invalid Pauli operator {pauli!r} in {observable!r}")

    obs_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{observable}".encode("utf-8")).digest()[:8],
        "big",
    )
    return sample_counts(rot, qubits, shots, obs_seed)


def expectation_from_observable_counts(
    observable: str,
    obs_counts: dict[str, int],
    shots: int,
) -> float:
    if not isinstance(observable, str) or not observable or any(op not in "IXYZ" for op in observable):
        raise ContractError(f"invalid Pauli observable {observable!r}")
    if type(shots) is not int or shots <= 0:
        raise ContractError(f"shots must be a positive integer, got {shots!r}")
    if not isinstance(obs_counts, dict):
        raise ContractError("obs_counts must be a dict")
    active_positions = [idx for idx, op in enumerate(observable) if op != "I"]
    weighted_sum = 0
    total_shots = 0
    for bitstring, count in obs_counts.items():
        if not isinstance(bitstring, str) or len(bitstring) != len(observable) or set(bitstring) - {"0", "1"}:
            raise ContractError(
                f"bitstring {bitstring!r} length/format mismatch for observable {observable!r} (expected {len(observable)} bits)"
            )
        if type(count) is not int or count < 0:
            raise ContractError(f"invalid shot count {count!r} for bitstring {bitstring!r}")
        parity = sum(1 for pos in active_positions if bitstring[pos] == "1") & 1
        eigenvalue = -1 if parity else 1
        weighted_sum += eigenvalue * count
        total_shots += count
    if total_shots != shots:
        raise RuntimeError(f"shot conservation violated for {observable}: {total_shots} != {shots}")
    return max(-1.0, min(1.0, weighted_sum / shots))


def evaluate_observables(
    state: list[complex],
    qubits: int,
    observables: tuple[str, ...],
    shots: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, dict[str, int]], dict[str, float], dict[str, float]]:
    exact_values: dict[str, float] = {}
    observable_counts: dict[str, dict[str, int]] = {}
    expectation_values: dict[str, float] = {}
    expectation_sem: dict[str, float] = {}

    for obs in observables:
        exact_values[obs] = exact_pauli_expectation(state, qubits, obs)
        counts = sample_observable_counts(state, qubits, obs, shots, seed)
        observable_counts[obs] = counts
        est = expectation_from_observable_counts(obs, counts, shots)
        expectation_values[obs] = est
        expectation_sem[obs] = math.sqrt(max(0.0, 1.0 - est * est) / shots)

    return exact_values, observable_counts, expectation_values, expectation_sem
