"""Unit and independent-oracle verification tests for G7.5 (qosys.exec.v1, qosys.qhal.v1, OpenQASM 3)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import unittest
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError

import qosys_vqpu.contract as v0_contract
from qosys_v1 import (
    CONTRACT_VERSION,
    RESULT_VERSION,
    ContractError,
    ExecutionRequestV1,
    VirtualQPUV1Controller,
    compile_openqasm3,
    execute_v1,
    lower_openqasm3,
    parse_openqasm3_to_v1,
    run_v1,
)
from qosys_v1.simulator import execute_statevector

ROOT = Path(__file__).resolve().parents[1]
INTERFACES = ROOT / "interfaces"

_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
_P0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
_P1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_PAULI_MATS = {"I": _I2, "X": _X2, "Y": _Y2, "Z": _Z2}


def _kron_qubits(qubits: int, per_qubit: dict[int, np.ndarray]) -> np.ndarray:
    """Build 2^n x 2^n Kronecker operator matching QOSys qubit 0 = LSB convention."""
    op = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for q in range(qubits - 1, -1, -1):
        op = np.kron(op, per_qubit.get(q, _I2))
    return op


def _oracle_gate_unitary(qubits: int, op: dict) -> np.ndarray:
    gate = op["gate"]
    targets = op["targets"]
    if gate == "H":
        return _kron_qubits(qubits, {targets[0]: _H2})
    if gate == "X":
        return _kron_qubits(qubits, {targets[0]: _X2})
    if gate == "RX":
        theta = op["params"][0]
        mat = math.cos(0.5 * theta) * _I2 - 1.0j * math.sin(0.5 * theta) * _X2
        return _kron_qubits(qubits, {targets[0]: mat})
    if gate == "RY":
        theta = op["params"][0]
        mat = math.cos(0.5 * theta) * _I2 - 1.0j * math.sin(0.5 * theta) * _Y2
        return _kron_qubits(qubits, {targets[0]: mat})
    if gate == "RZ":
        theta = op["params"][0]
        mat = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(np.complex128)
        return _kron_qubits(qubits, {targets[0]: mat})
    if gate == "CX":
        c, t = targets
        return _kron_qubits(qubits, {c: _P0}) + _kron_qubits(qubits, {c: _P1, t: _X2})
    if gate == "CZ":
        a, b = targets
        return _kron_qubits(qubits, {a: _P0}) + _kron_qubits(qubits, {a: _P1, b: _Z2})
    if gate == "SWAP":
        a, b = targets
        return 0.5 * (
            _kron_qubits(qubits, {})
            + _kron_qubits(qubits, {a: _X2, b: _X2})
            + _kron_qubits(qubits, {a: _Y2, b: _Y2})
            + _kron_qubits(qubits, {a: _Z2, b: _Z2})
        )
    raise AssertionError(f"Unexpected gate {gate}")


def _oracle_pauli_matrix(obs: str) -> np.ndarray:
    mat = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in obs:
        mat = np.kron(mat, _PAULI_MATS[ch])
    return mat


def _base_v1_request(**overrides) -> dict:
    req = {
        "contract_version": "qosys.exec.v1",
        "request_id": "g75-unit-test",
        "backend": "vqpu.local",
        "qubits": 2,
        "shots": 1024,
        "seed": 20261202,
        "requirements": {"physical_qpu": False},
        "program": [
            {"gate": "H", "targets": [0]},
            {"gate": "CX", "targets": [0, 1]},
            {"gate": "MEASURE_ALL", "targets": []},
        ],
    }
    req.update(overrides)
    return req


class G75SchemaAndContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.req_schema = json.loads((INTERFACES / "qosys.exec.v1.schema.json").read_text(encoding="utf-8"))
        cls.res_schema = json.loads((INTERFACES / "qosys.exec.result.v1.schema.json").read_text(encoding="utf-8"))
        cls.qhal_v1 = json.loads((INTERFACES / "qosys.qhal.v1.json").read_text(encoding="utf-8"))
        cls.req_validator = Draft202012Validator(cls.req_schema, format_checker=FormatChecker())
        cls.res_validator = Draft202012Validator(cls.res_schema, format_checker=FormatChecker())

    def test_v1_schemas_valid_draft_2020_12_and_qhal_v1(self) -> None:
        Draft202012Validator.check_schema(self.req_schema)
        Draft202012Validator.check_schema(self.res_schema)
        self.assertEqual(self.qhal_v1["interface"], "qosys.qhal.v1")
        self.assertIn("CONTROLLER_EMULATION", json.dumps(self.qhal_v1))
        self.assertIn("REMOTE_PROTOCOL_EMULATION", json.dumps(self.qhal_v1))
        self.assertIn("OUTCOME_UNKNOWN", self.qhal_v1["errors"])
        self.assertEqual(CONTRACT_VERSION, "qosys.exec.v1")
        self.assertEqual(RESULT_VERSION, "qosys.exec.result.v1")

    def test_contract_error_reuses_v0_exception_class(self) -> None:
        self.assertIs(ContractError, v0_contract.ContractError)
        with self.assertRaises(v0_contract.ContractError):
            execute_v1(_base_v1_request(qubits=0))

    def test_strict_non_coercion_and_error_message_isolation(self) -> None:
        invalid_cases = [
            _base_v1_request(qubits=0),
            _base_v1_request(qubits=13),
            _base_v1_request(qubits=True),
            _base_v1_request(qubits="2"),
            _base_v1_request(shots=0),
            _base_v1_request(shots=1_000_001),
            _base_v1_request(shots=10.5),
            _base_v1_request(seed=-1),
            _base_v1_request(seed=1 << 64),
            _base_v1_request(seed=False),
            _base_v1_request(backend=" vqpu.local "),
            _base_v1_request(requirements={"physical_qpu": True}),
            _base_v1_request(requirements={"physical_qpu": "false"}),
            _base_v1_request(program=[{"gate": "RX", "targets": [0], "params": [float("nan")]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "RY", "targets": [0], "params": [float("inf")]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "RZ", "targets": [0], "params": [float("-inf")]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "RX", "targets": [0], "params": ["0.5"]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "RX", "targets": [0], "params": [True]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "RX", "targets": [True], "params": [0.5]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "CZ", "targets": [0, 0]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "SWAP", "targets": [1, 1]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "CZ", "targets": [0, 2]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "H", "targets": [-1]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "H", "targets": [0]}]),
            _base_v1_request(program=[{"gate": "MEASURE_ALL", "targets": []}, {"gate": "H", "targets": [0]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "H", "targets": [0]}], observables=[]),
            _base_v1_request(program=[{"gate": "H", "targets": [0]}], observables=[""]),
            _base_v1_request(program=[{"gate": "H", "targets": [0]}], observables=["XYZ"]),
            _base_v1_request(program=[{"gate": "H", "targets": [0]}], observables=["XA"]),
            _base_v1_request(program=[{"gate": "h", "targets": [0]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "rx", "targets": [0], "params": [0.5]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(program=[{"gate": "RX", "targets": [0], "params": [10**400]}, {"gate": "MEASURE_ALL", "targets": []}]),
            _base_v1_request(extra_unknown=42),
        ]
        for case in invalid_cases:
            with self.subTest(case=case):
                with self.assertRaises(ContractError) as ctx:
                    ExecutionRequestV1.from_dict(case)
                self.assertNotIn("contract_version", str(ctx.exception).lower())

    def test_result_schema_enforces_physical_qpu_and_emulation_rules(self) -> None:
        res_meas = execute_v1(_base_v1_request())
        self.res_validator.validate(res_meas)

        obs_req = _base_v1_request(
            program=[{"gate": "H", "targets": [0]}, {"gate": "CX", "targets": [0, 1]}],
            observables=["ZZ", "XX", "YY", "ZI", "IZ"],
        )
        self.req_validator.validate(obs_req)
        res_obs = run_v1(obs_req)
        self.res_validator.validate(res_obs)
        self.assertEqual(res_obs["counts"], {})

        forged_phys = dict(
            res_meas,
            reported_evidence_class="CONTROLLER_EMULATION",
            evidence_class="CONTROLLER_EMULATION",
            evidence_source="CONTROLLER_EMULATION_TRACE",
            physical_qpu_executed=True,
        )
        with self.assertRaises(ValidationError):
            self.res_validator.validate(forged_phys)

        valid_g8a = dict(
            res_meas,
            backend_id="qubic_emu",
            reported_evidence_class="CONTROLLER_EMULATION",
            evidence_class="CONTROLLER_EMULATION",
            evidence_source="CONTROLLER_EMULATION_TRACE",
            physical_qpu_executed=False,
            measured_latency_ns=125000,
            measured_jitter_ns=350,
            controller_firmware_hash="a" * 64,
            configuration_hash="b" * 64,
            controller_clock_domain="CONTROLLER_MONOTONIC",
            device_timestamps=[
                {"stage": "configure", "tick_ns": 1000, "clock_domain": "CONTROLLER_MONOTONIC"},
                {"stage": "readout", "tick_ns": 126000, "clock_domain": "CONTROLLER_MONOTONIC"},
            ],
        )
        self.res_validator.validate(valid_g8a)


class G75UnitaryAndPauliOracleTests(unittest.TestCase):
    def test_independent_numpy_kronecker_unitary_and_pauli_oracle(self) -> None:
        rng = random.Random(20261202)
        max_prob_err = 0.0
        max_pauli_err = 0.0
        paulis_by_n = {
            1: ["I", "X", "Y", "Z"],
            2: ["II", "ZI", "IZ", "ZZ", "XX", "YY", "XY", "YX"],
            3: ["IZZ", "ZIX", "XYZ", "YYY", "ZXI"],
            4: ["ZIII", "IZII", "IIZI", "IIIZ", "XYZI", "ZZXX", "YYZZ"],
        }

        for qubits in range(1, 5):
            for trial in range(8):
                ops: list[dict] = []
                for _ in range(12):
                    gate = rng.choice(["H", "X", "RX", "RY", "RZ"] + (["CX", "CZ", "SWAP"] if qubits >= 2 else []))
                    if gate in {"H", "X"}:
                        ops.append({"gate": gate, "targets": [rng.randrange(qubits)]})
                    elif gate in {"RX", "RY", "RZ"}:
                        angle = rng.uniform(-2.5 * math.pi, 2.5 * math.pi)
                        ops.append({"gate": gate, "targets": [rng.randrange(qubits)], "params": [angle]})
                    else:
                        t0, t1 = rng.sample(range(qubits), 2)
                        ops.append({"gate": gate, "targets": [t0, t1]})

                req = _base_v1_request(
                    request_id=f"oracle-q{qubits}-t{trial}",
                    qubits=qubits,
                    shots=2048,
                    seed=1000 + qubits * 100 + trial,
                    program=ops + [{"gate": "MEASURE_ALL", "targets": []}],
                    observables=paulis_by_n[qubits],
                )
                parsed = ExecutionRequestV1.from_dict(req)
                sim_state = np.array(execute_statevector(parsed.qubits, parsed.operations), dtype=np.complex128)

                oracle_u = np.eye(1 << qubits, dtype=np.complex128)
                for op in ops:
                    oracle_u = _oracle_gate_unitary(qubits, op) @ oracle_u
                psi0 = np.zeros(1 << qubits, dtype=np.complex128)
                psi0[0] = 1.0 + 0.0j
                oracle_state = oracle_u @ psi0

                oracle_probs = np.abs(oracle_state) ** 2
                sim_probs = np.abs(sim_state) ** 2
                prob_err = float(np.max(np.abs(sim_probs - oracle_probs)))
                max_prob_err = max(max_prob_err, prob_err)
                self.assertLessEqual(prob_err, 1e-12)

                res = VirtualQPUV1Controller().execute(req)
                self.assertEqual(sum(res["counts"].values()), 2048)

                for obs in paulis_by_n[qubits]:
                    p_mat = _oracle_pauli_matrix(obs)
                    evals, evecs = np.linalg.eigh(p_mat)
                    self.assertTrue(np.allclose(np.abs(evals), 1.0, atol=1e-12))
                    proj_probs = np.abs(evecs.conj().T @ oracle_state) ** 2
                    oracle_exp = float(np.real(np.sum(evals * proj_probs)))
                    direct_exp = float(np.real(oracle_state.conj().T @ p_mat @ oracle_state))
                    self.assertLessEqual(abs(oracle_exp - direct_exp), 1e-12)

                    sim_exact = res["exact_expectation_values"][obs]
                    pauli_err = abs(sim_exact - oracle_exp)
                    max_pauli_err = max(max_pauli_err, pauli_err)
                    self.assertLessEqual(pauli_err, 1e-12)

                    obs_counts = res["observable_counts"][obs]
                    self.assertEqual(sum(obs_counts.values()), 2048)
                    est = res["expectation_values"][obs]
                    expected_sem = math.sqrt(max(0.0, 1.0 - est * est) / 2048)
                    self.assertAlmostEqual(res["expectation_sem"][obs], expected_sem, places=12)

        self.assertLessEqual(max_prob_err, 1e-12)
        self.assertLessEqual(max_pauli_err, 1e-12)

    def test_asymmetric_pauli_and_qubit_lsb_convention(self) -> None:
        # Prepare |q1=0, q0=1> -> computational bitstring "01"
        req = _base_v1_request(
            qubits=2,
            shots=512,
            seed=7,
            program=[{"gate": "X", "targets": [0]}, {"gate": "MEASURE_ALL", "targets": []}],
            observables=["ZI", "IZ", "ZZ"],
        )
        res = execute_v1(req)
        self.assertEqual(res["counts"], {"01": 512})
        self.assertAlmostEqual(res["exact_expectation_values"]["ZI"], 1.0, places=12)
        self.assertAlmostEqual(res["exact_expectation_values"]["IZ"], -1.0, places=12)
        self.assertAlmostEqual(res["exact_expectation_values"]["ZZ"], -1.0, places=12)
        self.assertAlmostEqual(res["expectation_values"]["ZI"], 1.0, places=12)
        self.assertAlmostEqual(res["expectation_values"]["IZ"], -1.0, places=12)


class G75OpenQASM3FrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema = json.loads((INTERFACES / "qosys.exec.v1.schema.json").read_text(encoding="utf-8"))
        cls.validator = Draft202012Validator(schema, format_checker=FormatChecker())

    def test_lowering_aliases_and_pi_tau_expressions(self) -> None:
        self.assertIs(compile_openqasm3, lower_openqasm3)
        self.assertIs(parse_openqasm3_to_v1, lower_openqasm3)
        qasm = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\n'
            "rx(pi / 2) q[0];\nry(-tau / 8) q[1];\nrz(2 * pi / 3) q[0];\n"
            "cz q[0], q[1];\nswap q[1], q[0];\nc = measure q;\n"
        )
        ir = lower_openqasm3(qasm, request_id="g75-qasm-angles", shots=256, seed=11)
        self.validator.validate(ir)
        self.assertAlmostEqual(ir["program"][0]["params"][0], math.pi / 2, places=12)
        self.assertAlmostEqual(ir["program"][1]["params"][0], -math.tau / 8, places=12)
        self.assertAlmostEqual(ir["program"][2]["params"][0], 2 * math.pi / 3, places=12)
        self.assertEqual(ir["program"][3], {"gate": "CZ", "targets": [0, 1]})
        self.assertEqual(ir["program"][4], {"gate": "SWAP", "targets": [1, 0]})
        self.assertEqual(ir["program"][5], {"gate": "MEASURE_ALL", "targets": []})

    def test_comment_and_whitespace_canonical_digest_invariance(self) -> None:
        qasm_clean = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n'
        qasm_noisy = (
            "// leading comment\nOPENQASM   3.0;\n/* inline // tricky */ include \"stdgates.inc\" ;\n"
            "  qubit[2]\tq ;\nbit[2]  c;\n h q[0] ;\ncx  q[0] ,  q[1]; // trail\nc=measure q;\n"
        )
        ir_a = lower_openqasm3(qasm_clean, request_id="canon", shots=128, seed=1)
        ir_b = lower_openqasm3(qasm_noisy, request_id="canon", shots=128, seed=1)
        self.assertEqual(
            hashlib.sha256(json.dumps(ir_a, sort_keys=True).encode()).hexdigest(),
            hashlib.sha256(json.dumps(ir_b, sort_keys=True).encode()).hexdigest(),
        )

    def test_explicit_measurement_map_non_identity_vs_identity(self) -> None:
        qasm_perm = 'OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nx q[0];\nc[0] = measure q[1];\nc[1] = measure q[0];\n'
        ir_perm = lower_openqasm3(qasm_perm, request_id="perm", shots=64, seed=3)
        self.validator.validate(ir_perm)
        self.assertEqual(ir_perm["program"][-1]["measurement_map"], [1, 0])
        self.assertEqual(execute_v1(ir_perm)["counts"], {"10": 64})

        qasm_ident = 'OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nx q[0];\nc[0] = measure q[0];\nc[1] = measure q[1];\n'
        ir_ident = lower_openqasm3(qasm_ident, request_id="ident", shots=64, seed=3)
        self.assertNotIn("measurement_map", ir_ident["program"][-1])
        self.assertEqual(execute_v1(ir_ident)["counts"], {"01": 64})

    def test_fail_closed_unsupported_and_malformed_openqasm3(self) -> None:
        bad_sources = [
            "",
            "   ",
            "OPENQASM 2.0;\nqreg q[2];\nh q[0];\n",
            "OPENQASM 3.0;\nqubit[1] q\nh q[0];\n",
            "OPENQASM 3.0;\n/* unterminated",
            'OPENQASM 3.0;\ninclude "custom.inc";\nqubit[1] q;\nbit[1] c;\nc = measure q;\n',
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nfor int i in [0:2] { h q[i]; }\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nwhile (true) { h q[0]; }\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nc[0] = measure q[0];\nif (c == 1) x q[0];\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nreset q[0];\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nbarrier q[0];\nc = measure q;\n",
            'OPENQASM 3.0;\ndefcalgrammar "openpulse";\nqubit[1] q;\nbit[1] c;\nc = measure q;\n',
            "OPENQASM 3.0;\ndefcal x q[0] {}\nqubit[1] q;\nbit[1] c;\nc = measure q;\n",
            "OPENQASM 3.0;\ncal {}\nqubit[1] q;\nbit[1] c;\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nbox { h q[0]; }\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\ndelay[10ns] q[0];\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nlet alias = q[0];\nc = measure q;\n",
            "OPENQASM 3.0;\ngate custom a { h a; }\nqubit[1] q;\nbit[1] c;\ncustom q[0];\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nh q[0];\nc[0] = measure q[0];\nx q[0];\nc[0] = measure q[0];\n",
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nh q[2];\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nc[0] = measure q[0];\nc[0] = measure q[1];\n",
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nc[0] = measure q[0];\n",
            "OPENQASM 3.0;\nqubit[2] q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nrx(__import__('os').system('echo pwn')) q[0];\nc = measure q;\n",
            f"OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nrx({'9' * 400}) q[0];\nc = measure q;\n",
            f"OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nrx({'9' * 5000}) q[0];\nc = measure q;\n",
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nrx(1e309) q[0];\nc = measure q;\n",
        ]
        for snippet in bad_sources:
            with self.subTest(snippet=snippet):
                with self.assertRaises(ContractError):
                    lower_openqasm3(snippet, request_id="bad", shots=16, seed=1)


if __name__ == "__main__":
    unittest.main()
