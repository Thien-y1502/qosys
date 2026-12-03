from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError

from qosys_vqpu.contract import CONTRACT_VERSION, ContractError, ExecutionRequest
from qosys_formal.lifecycle import Phase


ROOT = Path(__file__).resolve().parents[1]
INTERFACES = ROOT / "interfaces"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class ArchitectureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exec_schema = load_json(INTERFACES / "qosys.exec.v0.schema.json")
        cls.exec_validator = Draft202012Validator(cls.exec_schema, format_checker=FormatChecker())
        cls.valid_request = load_json(ROOT / "tests/fixtures/g4/qosys_exec_v0_bell.json")

    def test_all_json_schemas_are_valid_2020_12_schemas(self) -> None:
        schemas = sorted(INTERFACES.glob("*.schema.json"))
        self.assertGreaterEqual(len(schemas), 5)
        for path in schemas:
            Draft202012Validator.check_schema(load_json(path))

    def test_current_vqpu_request_matches_frozen_wire_schema_and_parser(self) -> None:
        self.exec_validator.validate(self.valid_request)
        parsed = ExecutionRequest.from_dict(self.valid_request)
        self.assertEqual(CONTRACT_VERSION, "qosys.exec.v0")
        self.assertEqual(parsed.qubits, 2)
        self.assertEqual(parsed.seed, 20261109)

    def test_unknown_fields_and_operations_fail_schema_validation(self) -> None:
        unknown = dict(self.valid_request, extra="must reject")
        with self.assertRaises(ValidationError):
            self.exec_validator.validate(unknown)
        unsupported = dict(self.valid_request)
        unsupported["program"] = [{"gate": "T", "targets": [0]}]
        with self.assertRaises(ValidationError):
            self.exec_validator.validate(unsupported)

    def test_seed_and_request_id_wire_bounds_are_enforced_in_schema_and_runtime(self) -> None:
        for invalid_seed in (-1, 1 << 64):
            request = dict(self.valid_request, seed=invalid_seed)
            with self.assertRaises(ValidationError):
                self.exec_validator.validate(request)
            with self.assertRaisesRegex(ContractError, "unsigned 64-bit"):
                ExecutionRequest.from_dict(request)
        request = dict(self.valid_request, request_id="x" * 129)
        with self.assertRaises(ValidationError):
            self.exec_validator.validate(request)
        with self.assertRaisesRegex(ContractError, "request_id"):
            ExecutionRequest.from_dict(request)
        for invalid_id in (" leading", "trailing ", "line\nbreak"):
            request = dict(self.valid_request, request_id=invalid_id)
            with self.assertRaises(ValidationError):
                self.exec_validator.validate(request)
            with self.assertRaises(ContractError):
                ExecutionRequest.from_dict(request)
        request = dict(self.valid_request, backend=" vqpu.local ")
        with self.assertRaises(ValidationError):
            self.exec_validator.validate(request)
        with self.assertRaisesRegex(ContractError, "unsupported backend"):
            ExecutionRequest.from_dict(request)

    def test_schema_valid_physical_requirement_is_still_rejected_semantically(self) -> None:
        request = dict(self.valid_request)
        request["requirements"] = {"physical_qpu": True}
        self.exec_validator.validate(request)
        with self.assertRaisesRegex(ContractError, "refusing semantic downgrade"):
            ExecutionRequest.from_dict(request)

    def test_cross_field_program_rules_are_enforced_by_runtime(self) -> None:
        invalid_programs = [
            [
                {"gate": "MEASURE_ALL", "targets": []},
                {"gate": "H", "targets": [0]},
                {"gate": "MEASURE_ALL", "targets": []},
            ],
            [
                {"gate": "CX", "targets": [0, 0]},
                {"gate": "MEASURE_ALL", "targets": []},
            ],
            [
                {"gate": "H", "targets": [2]},
                {"gate": "MEASURE_ALL", "targets": []},
            ],
        ]
        for program in invalid_programs:
            request = dict(self.valid_request, program=program)
            self.exec_validator.validate(request)
            with self.assertRaises(ContractError):
                ExecutionRequest.from_dict(request)

    def test_syscall_and_backend_contracts_have_unique_versioned_interfaces(self) -> None:
        syscall = load_json(INTERFACES / "qosys.sys.v0.json")
        qhal = load_json(INTERFACES / "qosys.qhal.v0.json")
        qdriver = load_json(INTERFACES / "qosys.qdriver.v0.json")
        numbers = [call["number"] for call in syscall["syscalls"]]
        names = [call["name"] for call in syscall["syscalls"]]
        self.assertEqual(len(numbers), len(set(numbers)))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(syscall["abi"], "qosys.sys.v0")
        rights = syscall["handle_right_bits"]
        self.assertEqual(set(rights), set(syscall["handle_rights"]))
        self.assertEqual(len(set(rights.values())), len(rights))
        self.assertTrue(all(bit > 0 and bit & (bit - 1) == 0 for bit in rights.values()))
        self.assertIn("unknown bits are rejected with EINVAL", syscall["handle_right_encoding"])
        self.assertIn("every live handle", syscall["handle_right_encoding"])
        calls = {call["name"]: call for call in syscall["syscalls"]}
        self.assertIn("requires CLOSE right", calls["SYS_HANDLE_CLOSE"]["constraints"])
        self.assertIn("must include CLOSE", calls["SYS_IPC_SEND"]["constraints"])
        self.assertIn("known mask including CLOSE", calls["SYS_HANDLE_TRANSFER"]["constraints"])
        self.assertEqual(qhal["interface"], "qosys.qhal.v0")
        self.assertEqual(qdriver["interface"], "qosys.qdriver.v0")
        self.assertFalse(syscall["service_boundary"]["kernel_quantum_policy"])
        self.assertFalse(qdriver["virtual_backend_profile"]["physical_qpu"])
        terminal_phases = {"COMPLETED", "REJECTED", "FAILED", "CANCELLED", "TIMED_OUT"}
        self.assertEqual(set(qhal["result"]["status_enum"]), terminal_phases)
        self.assertTrue(terminal_phases.issubset({phase.value for phase in Phase}))

    def test_traceability_rows_reference_valid_requirements_and_real_interfaces(self) -> None:
        traceability = load_json(INTERFACES / "qosys.arch.v0.traceability.json")
        rows = traceability["requirements"]
        ids = [row["id"] for row in rows]
        self.assertGreaterEqual(len(rows), 10)
        self.assertEqual(len(ids), len(set(ids)))
        for row in rows:
            for key in ("requirement", "formal_object", "component_api", "evidence", "state"):
                self.assertTrue(row[key], f"{row['id']} lacks {key}")
            for marker in re.findall(r"interfaces/[A-Za-z0-9_.-]+", row["component_api"]):
                self.assertTrue((ROOT / marker).is_file(), f"{row['id']} references missing {marker}")

    def test_qdriver_manifest_is_a_claim_not_trusted_physical_evidence(self) -> None:
        schema = load_json(INTERFACES / "qosys.qhal.v0.manifest.schema.json")
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        virtual_manifest = {
            "abi": "qosys.qhal.v0",
            "backend_id": "vqpu.local",
            "backend_version": "0.1.0",
            "claimed_evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "manifest_generation": 1,
            "max_qubits": 12,
            "operations": ["H", "X", "CX", "MEASURE_ALL"],
            "mid_circuit_measurement": False,
            "noise_model": "none",
            "claimed_physical_qpu": False,
            "clock_domain": "HOST_MONOTONIC",
            "calibration_id": "vqpu-ideal-profile",
            "calibration_valid_until": None,
        }
        validator.validate(virtual_manifest)
        driver_claim = dict(
            virtual_manifest,
            claimed_evidence_class="PHYSICAL_QPU",
            claimed_physical_qpu=True,
            calibration_valid_until="2026-11-10T00:00:00Z",
        )
        # A structurally consistent backend claim is still not trusted evidence.
        validator.validate(driver_claim)

    def test_qhal_driver_report_is_separate_from_execution_result_schema(self) -> None:
        schema = load_json(INTERFACES / "qosys.qhal.v0.result.schema.json")
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        driver_result = {
            "abi": "qosys.qhal.v0",
            "request_id": "g4-test",
            "attempt_id": "g4-test-attempt-1",
            "status": "COMPLETED",
            "request_sha256": "a" * 64,
            "backend_id": "vqpu.local",
            "backend_version": "0.1.0",
            "manifest_generation": 1,
            "reported_evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "reported_physical_qpu": False,
            "shots": 2,
            "counts": {"00": 1, "11": 1},
            "seed_policy": {"kind": "SEEDED_PRNG", "seed": 7},
            "started_at_utc": "2026-11-09T00:00:00Z",
            "finished_at_utc": "2026-11-09T00:00:01Z",
            "service_duration_ns": 1000000000,
            "service_clock_domain": "HOST_MONOTONIC",
            "device_timestamps": [],
            "transformations": [],
            "calibration_id": "vqpu-ideal-profile",
            "error": None,
        }
        validator.validate(driver_result)

        trusted_schema = load_json(INTERFACES / "qosys.exec.result.v0.schema.json")
        trusted_validator = Draft202012Validator(trusted_schema, format_checker=FormatChecker())
        trusted = {
            "result_version": "qosys.exec.result.v0",
            "request_id": "g4-test",
            "attempt_id": "g4-test-attempt-1",
            "status": "COMPLETED",
            "request_sha256": "a" * 64,
            "backend_id": "vqpu.local",
            "backend_version": "0.1.0",
            "manifest_generation": 1,
            "reported_evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "evidence_source": "LOCAL_BACKEND_ALLOWLIST",
            "physical_qpu_executed": False,
            "provider_job_id": None,
            "shots": 2,
            "counts": {"00": 1, "11": 1},
            "seed_policy": {"kind": "SEEDED_PRNG", "seed": 7},
            "started_at_utc": "2026-11-09T00:00:00Z",
            "finished_at_utc": "2026-11-09T00:00:01Z",
            "service_duration_ns": 1000000000,
            "service_clock_domain": "HOST_MONOTONIC",
            "device_timestamps": [],
            "transformations": [],
            "calibration_id": "vqpu-ideal-profile",
            "noise_model_id": None,
            "evidence_attestation": None,
        }
        trusted_validator.validate(trusted)
        trusted_noise_result = dict(
            trusted,
            backend_id="vqpu.noise.local",
            reported_evidence_class="NOISE_MODEL_SIMULATION",
            evidence_class="NOISE_MODEL_SIMULATION",
            evidence_source="NOISE_MODEL_CONFIGURATION",
            calibration_id=None,
            noise_model_id="qosys.depolarizing_pauli_trajectory.v1",
            evidence_attestation={
                "authority_id": "local-qexecd",
                "record_sha256": "c" * 64,
                "verification_method": "profile digest and local allowlist",
                "verified_at_utc": "2026-11-09T00:00:02Z",
            },
        )
        trusted_validator.validate(trusted_noise_result)
        forged = dict(
            trusted,
            reported_evidence_class="PHYSICAL_QPU",
            evidence_class="PHYSICAL_QPU",
            evidence_source="PROVIDER_JOB_RECEIPT",
            physical_qpu_executed=True,
            provider_job_id="fake-job",
        )
        with self.assertRaises(ValidationError):
            trusted_validator.validate(forged)
        shape_only = dict(
            forged,
            calibration_id="cal-2026-11-09",
            evidence_attestation={
                "authority_id": "provider.example",
                "device_id": "device-1",
                "job_id": "fake-job",
                "record_sha256": "b" * 64,
                "verification_method": "claimed signature verification",
                "verified_at_utc": "2026-11-09T00:00:02Z",
            },
        )
        # Structural acceptance is not cryptographic/provider verification.
        trusted_validator.validate(shape_only)

    def test_trusted_result_schema_binds_evidence_class_to_source(self) -> None:
        schema = load_json(INTERFACES / "qosys.exec.result.v0.schema.json")
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        base = {
            "result_version": "qosys.exec.result.v0", "request_id": "g4", "attempt_id": "a1",
            "status": "COMPLETED", "request_sha256": "a" * 64, "backend_id": "vqpu.local",
            "backend_version": "0.1.0", "manifest_generation": 1,
            "reported_evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "evidence_source": "LOCAL_BACKEND_ALLOWLIST", "physical_qpu_executed": False,
            "provider_job_id": None, "shots": 1, "counts": {"0": 1},
            "seed_policy": {"kind": "SEEDED_PRNG", "seed": 7},
            "started_at_utc": "2026-11-09T00:00:00Z", "finished_at_utc": "2026-11-09T00:00:01Z",
            "service_duration_ns": 1000000000, "service_clock_domain": "HOST_MONOTONIC",
            "device_timestamps": [], "transformations": [], "calibration_id": "vqpu-profile",
            "noise_model_id": None,
            "evidence_attestation": None,
        }
        validator.validate(base)
        attestation = {
            "authority_id": "local-qexecd", "record_sha256": "c" * 64,
            "verification_method": "digest and trust-policy validation",
            "verified_at_utc": "2026-11-09T00:00:02Z",
        }
        noise_result = dict(
            base, reported_evidence_class="NOISE_MODEL_SIMULATION",
            evidence_class="NOISE_MODEL_SIMULATION", evidence_source="NOISE_MODEL_CONFIGURATION",
            calibration_id=None, noise_model_id="depolarizing-v1", evidence_attestation=attestation,
        )
        validator.validate(noise_result)
        hil_result = dict(
            base, reported_evidence_class="CONTROLLER_HIL", evidence_class="CONTROLLER_HIL",
            evidence_source="CONTROLLER_TRACE_VALIDATION", calibration_id=None,
            evidence_attestation=dict(attestation, device_id="controller-1"),
        )
        validator.validate(hil_result)
        invalid_pairs = [
            ("IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING", "PROVIDER_JOB_RECEIPT"),
            ("NOISE_MODEL_SIMULATION", "LOCAL_BACKEND_ALLOWLIST"),
            ("CONTROLLER_HIL", "NOISE_MODEL_CONFIGURATION"),
            ("PHYSICAL_QPU", "LOCAL_BACKEND_ALLOWLIST"),
        ]
        for evidence_class, source in invalid_pairs:
            candidate = dict(base, evidence_class=evidence_class, evidence_source=source)
            if evidence_class == "PHYSICAL_QPU":
                candidate.update(
                    reported_evidence_class="PHYSICAL_QPU", physical_qpu_executed=True,
                    provider_job_id="job-1", calibration_id="cal-1",
                    evidence_attestation={
                        "authority_id": "provider", "device_id": "device", "job_id": "job-1",
                        "record_sha256": "b" * 64, "verification_method": "claimed",
                        "verified_at_utc": "2026-11-09T00:00:02Z",
                    },
                )
            with self.subTest(evidence_class=evidence_class, source=source):
                with self.assertRaises(ValidationError):
                    validator.validate(candidate)


if __name__ == "__main__":
    unittest.main()
