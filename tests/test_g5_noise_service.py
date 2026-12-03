from __future__ import annotations

import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from qosys_vqpu.contract import ContractError
from qosys_vqpu.noise import DepolarizingPauliNoise
from qosys_vqpu.noise_service import LocalNoiseQDriver, NoiseTrustPolicy, sha256_json
from qosys_formal.lifecycle import Event, Execution, Phase


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class NoiseServiceConformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = read_json("experiments/g5/noisy_bell_case.json")
        cls.profile = DepolarizingPauliNoise.from_dict(cls.case["model"])
        cls.request = cls.case["request"]
        cls.driver = LocalNoiseQDriver(cls.profile)
        allowlist = read_json("experiments/g5/noise_backend_allowlist.json")
        cls.manifest = allowlist["manifest"]
        cls.policy = NoiseTrustPolicy(
            cls.manifest["backend_id"], cls.manifest["backend_version"],
            allowlist["manifest_sha256"],
        )
        cls.schemas = {
            "request": read_json("interfaces/qosys.exec.noise.v1.schema.json"),
            "manifest": read_json("interfaces/qosys.qhal.noise.v1.manifest.schema.json"),
            "report": read_json("interfaces/qosys.qhal.noise.v1.result.schema.json"),
            "result": read_json("interfaces/qosys.exec.noise.result.v1.schema.json"),
        }

    def test_v1_request_manifest_driver_report_and_qexec_result_conform(self) -> None:
        for name, schema in self.schemas.items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
        Draft202012Validator(self.schemas["request"]).validate(self.request)
        Draft202012Validator(self.schemas["manifest"]).validate(self.manifest)
        report = self.driver.execute(self.request, "attempt-1")
        Draft202012Validator(self.schemas["report"]).validate(report)
        result = self.policy.validate(
            self.request, self.manifest, report, self.profile, "attempt-1"
        )
        Draft202012Validator(self.schemas["result"]).validate(result)
        self.assertEqual(result["evidence_class"], "NOISE_MODEL_SIMULATION")
        self.assertFalse(result["physical_qpu_executed"])
        self.assertEqual(result["counts"], {"00": 255, "01": 18, "10": 10, "11": 229})
        self.assertEqual(self.driver.manifest(), self.manifest)

    def test_report_cannot_promote_simulation_or_change_profile(self) -> None:
        report = self.driver.execute(self.request, "attempt-2")
        for mutation in (
            {"reported_physical_qpu": True},
            {"noise_model_sha256": "f" * 64},
            {"manifest_generation": self.manifest["manifest_generation"] + 1},
        ):
            with self.subTest(mutation=mutation):
                changed = dict(report, **mutation)
                with self.assertRaises(ContractError):
                    self.policy.validate(
                        self.request, self.manifest, changed, self.profile, "attempt-2"
                    )
        forged_physical = dict(report, reported_physical_qpu=True)
        with self.assertRaises(ValidationError):
            Draft202012Validator(self.schemas["report"]).validate(forged_physical)

    def test_result_accounting_and_allowlist_are_checked_semantically(self) -> None:
        report = self.driver.execute(self.request, "attempt-3")
        bad_counts = dict(report, counts=dict(report["counts"]))
        bad_counts["counts"]["00"] += 1
        with self.assertRaisesRegex(ContractError, "shot conservation"):
            self.policy.validate(self.request, self.manifest, bad_counts, self.profile, "attempt-3")

        rogue_manifest = dict(self.manifest, backend_version="0.1.1")
        with self.assertRaisesRegex(ContractError, "allowlist"):
            self.policy.validate(self.request, rogue_manifest, report, self.profile, "attempt-3")

        wrong_request = dict(self.request, noise_model_sha256="0" * 64)
        with self.assertRaisesRegex(ContractError, "does not match"):
            self.driver.execute(wrong_request, "attempt-4")

    def test_injected_fault_maps_to_failed_terminal_result_without_partial_counts(self) -> None:
        report = self.driver.execute(
            self.request, "attempt-fault", fault_at_operation=1
        )
        Draft202012Validator(self.schemas["report"]).validate(report)
        result = self.policy.validate(
            self.request, self.manifest, report, self.profile, "attempt-fault"
        )
        Draft202012Validator(self.schemas["result"]).validate(result)
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["shots"], 0)
        self.assertEqual(result["counts"], {})
        self.assertEqual(result["error"]["code"], "INJECTED_BACKEND_FAULT")

    def test_qhal_result_status_maps_to_g3_execution_lifecycle(self) -> None:
        completed_report = self.driver.execute(self.request, "attempt-lifecycle-ok")
        completed_result = self.policy.validate(
            self.request, self.manifest, completed_report, self.profile, "attempt-lifecycle-ok"
        )
        completed = Execution(
            self.request["request_id"], expected_shots=self.request["shots"]
        ).transition(Event.VALIDATE).transition(Event.BIND).transition(Event.START)
        if completed_result["status"] == "COMPLETED":
            completed = completed.transition(Event.COMPLETE, value=completed_result["shots"])
        self.assertEqual(completed.phase, Phase.COMPLETED)
        self.assertEqual(completed.result_count, self.request["shots"])

        failed_report = self.driver.execute(
            self.request, "attempt-lifecycle-fault", fault_at_operation=1
        )
        failed_result = self.policy.validate(
            self.request, self.manifest, failed_report, self.profile, "attempt-lifecycle-fault"
        )
        failed = Execution(
            self.request["request_id"], expected_shots=self.request["shots"]
        ).transition(Event.VALIDATE).transition(Event.BIND).transition(Event.START)
        if failed_result["status"] == "FAILED":
            failed = failed.transition(Event.FAIL)
        self.assertEqual(failed.phase, Phase.FAILED)
        self.assertEqual(failed_result["shots"], 0)
        self.assertEqual(failed_result["counts"], {})

    def test_result_is_bound_to_request_attempt_manifest_and_report_hashes(self) -> None:
        report = self.driver.execute(self.request, "attempt-hash")
        result = self.policy.validate(
            self.request, self.manifest, report, self.profile, "attempt-hash"
        )
        self.assertEqual(result["attestation"]["manifest_sha256"], self.policy.manifest_sha256)
        self.assertEqual(result["attestation"]["report_sha256"], sha256_json(report))
        self.assertEqual(result["request_sha256"], sha256_json(self.request))
        with self.assertRaisesRegex(ContractError, "identity, claim or profile"):
            self.policy.validate(
                self.request, self.manifest, report, self.profile, "wrong-attempt"
            )


if __name__ == "__main__":
    unittest.main()
