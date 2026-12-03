"""Unit and schema-conformance tests for G8a Emulated Open-Controller Driver (CONTROLLER_EMULATION)."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from qosys_v1.contract import ContractError
from qosys_v1.controller_emu import (
    EmulatedOpenControllerDriver,
    G8aControllerDriver,
    OpenControllerEmulator,
    validate_controller_report,
    validate_controller_timing,
    verify_controller_report,
)
from qosys_v1.openqasm3 import lower_openqasm3

ROOT = Path(__file__).resolve().parents[1]
INTERFACES = ROOT / "interfaces"


def _v1_req(**overrides) -> dict:
    req = {
        "contract_version": "qosys.exec.v1",
        "request_id": "g8a-unit-test",
        "backend": "qubic_emu",
        "qubits": 2,
        "shots": 256,
        "seed": 42,
        "requirements": {"physical_qpu": False},
        "program": [
            {"gate": "RY", "targets": [0], "params": [math.pi / 2]},
            {"gate": "CZ", "targets": [0, 1]},
            {"gate": "MEASURE_ALL", "targets": []},
        ],
        "observables": ["ZZ", "ZI", "IZ"],
    }
    req.update(overrides)
    return req


class G8aControllerEmulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema = json.loads((INTERFACES / "qosys.exec.result.v1.schema.json").read_text(encoding="utf-8"))
        cls.res_validator = Draft202012Validator(schema, format_checker=FormatChecker())

    def test_exported_aliases_and_distinct_profiles(self) -> None:
        self.assertIs(OpenControllerEmulator, EmulatedOpenControllerDriver)
        self.assertIs(G8aControllerDriver, EmulatedOpenControllerDriver)
        self.assertIs(verify_controller_report, validate_controller_timing)
        self.assertIs(validate_controller_report, validate_controller_timing)

        qubic = EmulatedOpenControllerDriver(profile="qubic_emu")
        qick = EmulatedOpenControllerDriver(profile="qick_emu")
        qdmi = EmulatedOpenControllerDriver(profile="qdmi_emu")
        generic = EmulatedOpenControllerDriver(profile="controller.emu")

        self.assertEqual(generic.backend_id, "qubic_emu")
        manifests = [d.manifest() for d in (qubic, qick, qdmi)]
        self.assertEqual(len({m["backend_id"] for m in manifests}), 3)
        self.assertEqual(len({m["controller_firmware_hash"] for m in manifests}), 3)
        self.assertEqual(len({m["configuration_hash"] for m in manifests}), 3)
        self.assertEqual(len({m["controller_clock_frequency_hz"] for m in manifests}), 3)
        for m in manifests:
            self.assertEqual(m["claimed_evidence_class"], "CONTROLLER_EMULATION")
            self.assertFalse(m["claimed_physical_qpu"])
            self.assertEqual(m["clock_domain"], "CONTROLLER_MONOTONIC")

        with self.assertRaises(ContractError):
            EmulatedOpenControllerDriver(profile="unknown_board")

    def test_nominal_execution_schema_valid_and_clock_separation(self) -> None:
        driver = EmulatedOpenControllerDriver(profile="qubic_emu")
        caps = driver.capabilities()
        self.assertEqual(caps["evidence_class"], "CONTROLLER_EMULATION")
        self.assertFalse(caps["physical_qpu"])
        self.assertEqual(driver.health()["status"], "HEALTHY")

        res = driver.execute(_v1_req(), attempt_id="att-g8a-nom-1")
        self.res_validator.validate(res)
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["evidence_class"], "CONTROLLER_EMULATION")
        self.assertEqual(res["reported_evidence_class"], "CONTROLLER_EMULATION")
        self.assertEqual(res["evidence_source"], "CONTROLLER_EMULATION_TRACE")
        self.assertFalse(res["physical_qpu_executed"])
        self.assertEqual(res["service_clock_domain"], "HOST_MONOTONIC")
        self.assertEqual(res["controller_clock_domain"], "CONTROLLER_MONOTONIC")
        self.assertGreater(res["measured_latency_ns"], 0)
        self.assertGreaterEqual(res["measured_jitter_ns"], 0)
        self.assertEqual(
            [t["stage"] for t in res["device_timestamps"]],
            ["configure", "prepare", "arm", "execute", "readout"],
        )
        ticks = [t["tick_ns"] for t in res["device_timestamps"]]
        self.assertEqual(ticks, sorted(ticks))
        self.assertEqual(len(set(ticks)), 5)
        self.assertEqual(sum(res["counts"].values()), 256)
        self.assertAlmostEqual(res["exact_expectation_values"]["ZI"], 1.0, places=12)
        self.assertAlmostEqual(res["exact_expectation_values"]["IZ"], 0.0, places=12)

        # Readout returns stored terminal result
        self.assertEqual(driver.readout("att-g8a-nom-1")["request_sha256"], res["request_sha256"])

    def test_zero_rewrite_substitution_across_profiles_and_openqasm3(self) -> None:
        qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n'
        ir = lower_openqasm3(qasm, request_id="g8a-qasm", shots=512, seed=99)
        raw_before = json.dumps(ir, sort_keys=True)

        results = {}
        for profile in ("qubic_emu", "qick_emu", "qdmi_emu"):
            drv = EmulatedOpenControllerDriver(profile=profile)
            out = drv.execute(ir, attempt_id=f"att-{profile}")
            self.res_validator.validate(out)
            self.assertEqual(out["status"], "COMPLETED")
            self.assertEqual(out["evidence_class"], "CONTROLLER_EMULATION")
            self.assertFalse(out["physical_qpu_executed"])
            self.assertTrue(set(out["counts"]).issubset({"00", "11"}))
            results[profile] = out

        self.assertEqual(json.dumps(ir, sort_keys=True), raw_before)
        self.assertEqual(len({r["request_sha256"] for r in results.values()}), 1)
        self.assertEqual(len({r["backend_id"] for r in results.values()}), 3)
        self.assertEqual(len({r["controller_firmware_hash"] for r in results.values()}), 3)

    def test_latency_jitter_monotonic_progression_across_runs(self) -> None:
        driver = EmulatedOpenControllerDriver(profile="qick_emu")
        prev_last_tick = 0
        for idx in range(5):
            res = driver.execute(_v1_req(seed=10 + idx), attempt_id=f"att-lat-{idx}")
            self.res_validator.validate(res)
            self.assertGreater(res["measured_latency_ns"], 0)
            self.assertGreaterEqual(res["measured_jitter_ns"], 0)
            ticks = [t["tick_ns"] for t in res["device_timestamps"]]
            self.assertGreater(ticks[0], prev_last_tick)
            prev_last_tick = ticks[-1]

    def test_fail_closed_stale_firmware_config_health_timeout_and_abort(self) -> None:
        driver = EmulatedOpenControllerDriver(profile="qubic_emu")

        stale = driver.execute(
            _v1_req(),
            attempt_id="att-stale",
            calibration_valid_until="2020-01-01T00:00:00Z",
        )
        self.res_validator.validate(stale)
        self.assertEqual(stale["status"], "REJECTED")
        self.assertFalse(stale["physical_qpu_executed"])
        self.assertEqual(stale["counts"], {})
        self.assertEqual(stale["shots"], 0)
        self.assertEqual(stale["error"]["code"], "STALE_MANIFEST")

        bad_fw = driver.execute(
            _v1_req(),
            attempt_id="att-fw",
            expected_firmware_hash="deadbeef" * 8,
        )
        self.res_validator.validate(bad_fw)
        self.assertEqual(bad_fw["status"], "REJECTED")
        self.assertFalse(bad_fw["physical_qpu_executed"])
        self.assertEqual(bad_fw["counts"], {})

        bad_cfg = driver.execute(
            _v1_req(),
            attempt_id="att-cfg",
            expected_configuration_hash="cafebabe" * 8,
        )
        self.res_validator.validate(bad_cfg)
        self.assertEqual(bad_cfg["status"], "REJECTED")
        self.assertFalse(bad_cfg["physical_qpu_executed"])
        self.assertEqual(bad_cfg["counts"], {})

        degraded = driver.execute(
            _v1_req(),
            attempt_id="att-deg",
            health_override="DEGRADED",
        )
        self.res_validator.validate(degraded)
        self.assertEqual(degraded["status"], "REJECTED")
        self.assertFalse(degraded["physical_qpu_executed"])
        self.assertEqual(degraded["counts"], {})

        timed_out = driver.execute(_v1_req(), attempt_id="att-to", deadline_ns=1)
        self.res_validator.validate(timed_out)
        self.assertEqual(timed_out["status"], "TIMED_OUT")
        self.assertFalse(timed_out["physical_qpu_executed"])
        self.assertEqual(timed_out["counts"], {})

        ab = driver.abort("att-to")
        self.assertEqual(ab["status"], "ALREADY_TERMINAL")
        self.assertFalse(ab["physical_qpu_executed"])
        self.assertEqual(ab["counts"], {})

        # Active pre-arm -> abort cancels without counts
        driver.prepare(_v1_req(), attempt_id="att-live-abort")
        driver.arm("att-live-abort")
        ab_live = driver.abort("att-live-abort")
        self.assertEqual(ab_live["status"], "CANCELLED")
        self.assertFalse(ab_live["physical_qpu_executed"])

        with self.assertRaises(ContractError):
            driver.execute(_v1_req(requirements={"physical_qpu": True}), attempt_id="att-phys")

    def test_validate_controller_timing_rejects_conflation_and_regression(self) -> None:
        invalid_reports = [
            {
                "service_clock_domain": "CONTROLLER_MONOTONIC",
                "device_timestamps": [
                    {"stage": "configure", "clock_domain": "CONTROLLER_MONOTONIC", "tick_ns": 100},
                ],
            },
            {
                "service_clock_domain": "HOST_MONOTONIC",
                "device_timestamps": [
                    {"stage": "arm", "clock_domain": "CONTROLLER_MONOTONIC", "tick_ns": 500},
                    {"stage": "readout", "clock_domain": "CONTROLLER_MONOTONIC", "tick_ns": 100},
                ],
            },
            {
                "service_clock_domain": "HOST_MONOTONIC",
                "device_timestamps": [
                    {"stage": "arm", "clock_domain": "CONTROLLER_MONOTONIC", "tick_ns": 500},
                    {"stage": "readout", "clock_domain": "CONTROLLER_MONOTONIC", "tick_ns": 500},
                ],
            },
            {
                "service_clock_domain": "HOST_MONOTONIC",
                "device_timestamps": [
                    {"stage": "arm", "clock_domain": "HOST_MONOTONIC", "tick_ns": 100},
                ],
            },
            {
                "service_clock_domain": "HOST_MONOTONIC",
                "device_timestamps": [],
            },
        ]
        for bad in invalid_reports:
            with self.subTest(bad=bad):
                with self.assertRaises(ContractError):
                    validate_controller_timing(bad)

    def test_empty_string_falsy_bypasses_and_terminal_attempt_immutability(self) -> None:
        driver = EmulatedOpenControllerDriver(profile="qubic_emu")

        for idx, kwargs in enumerate(
            (
                {"expected_firmware_hash": ""},
                {"expected_configuration_hash": ""},
                {"calibration_valid_until": ""},
                {"health_override": ""},
                {"controller_config": {"expected_firmware_hash": ""}},
                {"controller_config": {"expected_configuration_hash": ""}},
                {"controller_config": {"calibration_valid_until": ""}},
                {"controller_config": {"health_override": ""}},
            )
        ):
            with self.subTest(kwargs=kwargs):
                res = driver.execute(_v1_req(), attempt_id=f"att-empty-{idx}", **kwargs)
                self.res_validator.validate(res)
                self.assertEqual(res["status"], "REJECTED")
                self.assertEqual(res["counts"], {})
                self.assertEqual(res["shots"], 0)
                self.assertFalse(res["physical_qpu_executed"])

        driver.prepare(_v1_req(), attempt_id="att-term-cancel")
        ab1 = driver.abort("att-term-cancel")
        self.assertEqual(ab1["status"], "CANCELLED")
        ab2 = driver.abort("att-term-cancel")
        self.assertEqual(ab2["status"], "ALREADY_TERMINAL")
        self.assertEqual(ab2["terminal_status"], "CANCELLED")
        with self.assertRaises(ContractError):
            driver.execute(_v1_req(), attempt_id="att-term-cancel")
        with self.assertRaises(ContractError):
            driver.prepare(_v1_req(), attempt_id="att-term-cancel")
        with self.assertRaises(ContractError):
            driver.arm("att-term-cancel")

        done = driver.execute(_v1_req(), attempt_id="att-term-done")
        self.assertEqual(done["status"], "COMPLETED")
        with self.assertRaises(ContractError):
            driver.execute(_v1_req(), attempt_id="att-term-done")


if __name__ == "__main__":
    unittest.main()
