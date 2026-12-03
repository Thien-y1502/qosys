"""Unit and cryptographic receipt tests for G9a Remote Provider Adapter (REMOTE_PROTOCOL_EMULATION)."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from qosys_v1.contract import ContractError
from qosys_v1.remote_receipt import (
    G9aRemoteDriver,
    RemoteProviderAdapter,
    _canonical_json_bytes,
    _canonical_sha256,
    _signed_payload_fields,
    create_signed_receipt_bundle,
    enforce_receipt_policy,
    issue_test_receipt,
    verify_provider_receipt,
    verify_receipt,
)

ROOT = Path(__file__).resolve().parents[1]
INTERFACES = ROOT / "interfaces"


def _remote_req(**overrides) -> dict:
    req = {
        "contract_version": "qosys.exec.v1",
        "request_id": "g9a-unit-test",
        "backend": "remote.emu",
        "qubits": 2,
        "shots": 128,
        "seed": 77,
        "requirements": {"physical_qpu": False},
        "program": [
            {"gate": "RX", "targets": [0], "params": [math.pi]},
            {"gate": "CX", "targets": [0, 1]},
            {"gate": "MEASURE_ALL", "targets": []},
        ],
        "observables": ["ZZ", "ZI", "IZ"],
    }
    req.update(overrides)
    return req


class G9aRemoteReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema = json.loads((INTERFACES / "qosys.exec.result.v1.schema.json").read_text(encoding="utf-8"))
        cls.res_validator = Draft202012Validator(schema, format_checker=FormatChecker())

    def test_exported_aliases_and_emulation_execute_schema_valid(self) -> None:
        self.assertIs(G9aRemoteDriver, RemoteProviderAdapter)
        self.assertIs(issue_test_receipt, create_signed_receipt_bundle)
        self.assertIs(verify_receipt, verify_provider_receipt)

        adapter = RemoteProviderAdapter()
        manifest = adapter.manifest()
        self.assertEqual(manifest["claimed_evidence_class"], "REMOTE_PROTOCOL_EMULATION")
        self.assertFalse(manifest["claimed_physical_qpu"])

        res = adapter.execute(_remote_req(), attempt_id="att-g9a-1")
        self.res_validator.validate(res)
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["evidence_class"], "REMOTE_PROTOCOL_EMULATION")
        self.assertEqual(res["reported_evidence_class"], "REMOTE_PROTOCOL_EMULATION")
        self.assertEqual(res["evidence_source"], "REMOTE_EMULATION_ADAPTER")
        self.assertFalse(res["physical_qpu_executed"])
        self.assertTrue(res["provider_job_id"])
        self.assertEqual(res["service_clock_domain"], "HOST_MONOTONIC")
        self.assertEqual(res["provider_clock_domain"], "PROVIDER_REPORTED")
        self.assertEqual(res["counts"], {"11": 128})
        self.assertAlmostEqual(res["exact_expectation_values"]["ZZ"], 1.0, places=12)

    def test_submit_dedup_poll_cancel_and_transport_drop_outcome_unknown(self) -> None:
        adapter = RemoteProviderAdapter()
        sub1 = adapter.submit(_remote_req(), attempt_id="att-sub-1")
        sub2 = adapter.submit(_remote_req(), attempt_id="att-sub-1")
        self.assertEqual(sub1["provider_job_id"], sub2["provider_job_id"])
        self.assertEqual(sub1["status"], "PENDING")
        self.assertFalse(sub1["physical_qpu_executed"])

        p1 = adapter.poll(sub1["provider_job_id"])
        self.assertEqual(p1["status"], "PENDING")
        self.assertNotIn("counts", p1)

        p2 = adapter.poll(sub1["provider_job_id"])
        self.res_validator.validate(p2)
        self.assertEqual(p2["status"], "COMPLETED")
        self.assertFalse(p2["physical_qpu_executed"])
        self.assertEqual(p2["counts"], {"11": 128})

        c_done = adapter.cancel(sub1["provider_job_id"])
        self.assertEqual(c_done["status"], "ALREADY_TERMINAL")
        self.assertFalse(c_done["physical_qpu_executed"])

        sub_cancel = adapter.submit(_remote_req(request_id="g9a-cancel"), attempt_id="att-sub-cancel")
        c_ok = adapter.cancel(sub_cancel["provider_job_id"])
        self.assertEqual(c_ok["status"], "CANCELLED")
        self.assertFalse(c_ok["physical_qpu_executed"])

        dropped = adapter.execute(_remote_req(request_id="g9a-drop"), attempt_id="att-drop", simulate_transport_drop=True)
        self.res_validator.validate(dropped)
        self.assertEqual(dropped["status"], "OUTCOME_UNKNOWN")
        self.assertEqual(dropped["error"]["code"], "OUTCOME_UNKNOWN")
        self.assertEqual(dropped["counts"], {})
        self.assertEqual(dropped["shots"], 0)
        self.assertFalse(dropped["physical_qpu_executed"])

    def test_ed25519_receipt_verification_determinism_and_tamper_rejection(self) -> None:
        req_sha = "a" * 64
        man_sha = "b" * 64
        bundle = create_signed_receipt_bundle(
            req_sha,
            "att-receipt-1",
            man_sha,
            "emu-qpu-01",
            "job-001",
            "cal-2026-12-02",
        )
        # Never emit PEM headers; hex keys/signatures only
        bundle_dump = json.dumps(bundle)
        self.assertNotIn("BEGIN", bundle_dump)
        self.assertEqual(len(bundle["public_key"]), 64)
        self.assertEqual(len(bundle["receipt"]["signature"]), 128)

        v1 = verify_provider_receipt(
            bundle["receipt"],
            public_key=bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-receipt-1",
            expected_manifest_sha256=man_sha,
        )
        v2 = verify_provider_receipt(
            bundle["receipt"],
            public_key=bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-receipt-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertTrue(v1["verified"])
        self.assertEqual(v1["evidence_source"], "PROVIDER_JOB_RECEIPT")
        self.assertEqual(v1["evidence_class"], "PHYSICAL_QPU")
        self.assertTrue(v1["physical_qpu_executed"])
        self.assertEqual(v1["evidence_attestation"]["verification_method"], "ed25519")
        self.assertEqual(v1, v2)

        # 1-byte signature flip
        bad_sig_receipt = dict(bundle["receipt"])
        sig = bad_sig_receipt["signature"]
        bad_sig_receipt["signature"] = sig[:-1] + ("0" if sig[-1] != "0" else "1")
        r_sig = verify_provider_receipt(
            bad_sig_receipt,
            public_key=bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-receipt-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(r_sig["verified"])
        self.assertFalse(r_sig["physical_qpu_executed"])
        self.assertEqual(r_sig["evidence_source"], "NONE")

        # Wrong public key
        other_bundle = create_signed_receipt_bundle(
            req_sha, "att-receipt-other", man_sha, "emu-qpu-01", "job-002", "cal-2026-12-02"
        )
        r_key = verify_provider_receipt(
            bundle["receipt"],
            public_key=other_bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-receipt-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(r_key["verified"])
        self.assertFalse(r_key["physical_qpu_executed"])

        # Payload tampering (mutated device_id with old signature)
        tampered_payload = dict(bundle["receipt"], device_id="forged-device")
        r_tamper = verify_provider_receipt(
            tampered_payload,
            public_key=bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-receipt-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(r_tamper["verified"])
        self.assertFalse(r_tamper["physical_qpu_executed"])

        # Replay mismatch (request_sha256 / attempt_id / manifest_sha256 / counts_sha256)
        for kwargs in (
            {"expected_request_sha256": "f" * 64, "expected_attempt_id": "att-receipt-1", "expected_manifest_sha256": man_sha},
            {"expected_request_sha256": req_sha, "expected_attempt_id": "att-other", "expected_manifest_sha256": man_sha},
            {"expected_request_sha256": req_sha, "expected_attempt_id": "att-receipt-1", "expected_manifest_sha256": "e" * 64},
            {
                "expected_request_sha256": req_sha,
                "expected_attempt_id": "att-receipt-1",
                "expected_manifest_sha256": man_sha,
                "expected_counts_sha256": "9" * 64,
            },
        ):
            r_replay = verify_provider_receipt(bundle["receipt"], public_key=bundle["public_key"], **kwargs)
            self.assertFalse(r_replay["verified"])
            self.assertFalse(r_replay["physical_qpu_executed"])

        # Expired receipt
        expired_bundle = create_signed_receipt_bundle(
            req_sha,
            "att-exp",
            man_sha,
            "emu-qpu-01",
            "job-exp",
            "cal-exp",
            issued_at_utc="2020-01-01T00:00:00Z",
            expires_at_utc="2020-01-02T00:00:00Z",
        )
        r_exp = verify_provider_receipt(
            expired_bundle["receipt"],
            public_key=expired_bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-exp",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(r_exp["verified"])
        self.assertFalse(r_exp["physical_qpu_executed"])

    def test_enforce_receipt_policy_downgrades_unattested_and_accepts_valid(self) -> None:
        untrusted = {
            "result_version": "qosys.exec.result.v1",
            "request_id": "req-untrusted",
            "attempt_id": "att-untrusted",
            "status": "COMPLETED",
            "request_sha256": "a" * 64,
            "backend_id": "remote.qpu",
            "backend_version": "1.0.0",
            "manifest_generation": 1,
            "reported_physical_qpu": True,
            "reported_evidence_class": "PHYSICAL_QPU",
            "evidence_class": "PHYSICAL_QPU",
            "evidence_source": "PROVIDER_JOB_RECEIPT",
            "physical_qpu_executed": True,
            "provider_job_id": "fake-job",
            "shots": 16,
            "counts": {"00": 16},
            "seed_policy": {"kind": "PROVIDER_DEFINED", "seed": None},
            "started_at_utc": "2026-12-02T00:00:00Z",
            "finished_at_utc": "2026-12-02T00:00:01Z",
            "service_duration_ns": 1000,
            "service_clock_domain": "HOST_MONOTONIC",
            "device_timestamps": [],
            "transformations": [],
            "calibration_id": "cal-1",
            "noise_model_id": None,
            "evidence_attestation": None,
        }
        rejected = enforce_receipt_policy(untrusted)
        self.res_validator.validate(rejected)
        self.assertNotIn("reported_physical_qpu", rejected)
        self.assertEqual(rejected["status"], "REJECTED")
        self.assertEqual(rejected["evidence_class"], "UNVERIFIED_BACKEND_REPORT")
        self.assertEqual(rejected["evidence_source"], "NONE")
        self.assertFalse(rejected["physical_qpu_executed"])
        self.assertEqual(rejected["counts"], {})
        self.assertEqual(rejected["shots"], 0)

        # Minimal untrusted report (like t2_f08_04) also normalizes to schema-valid v1 result
        minimal_rejected = enforce_receipt_policy(
            {
                "reported_physical_qpu": True,
                "reported_evidence_class": "PHYSICAL_QPU",
                "evidence_attestation": None,
                "request_sha256": "a" * 64,
                "attempt_id": "att-minimal-untrusted",
            }
        )
        self.res_validator.validate(minimal_rejected)
        self.assertEqual(minimal_rejected["status"], "REJECTED")
        self.assertFalse(minimal_rejected["physical_qpu_executed"])

        # With genuine signed receipt -> verified & schema-valid (and strips envelope keys)
        bundle = create_signed_receipt_bundle(
            "a" * 64,
            "att-untrusted",
            "b" * 64,
            "emu-qpu-01",
            "fake-job",
            "cal-1",
            backend_id="remote.qpu",
            counts_sha256=_canonical_sha256(untrusted["counts"]),
        )
        attested_input = dict(untrusted)
        attested_input["noise_model_id"] = "stale-noise-should-clear"
        attested_input["receipt"] = bundle["receipt"]
        accepted = RemoteProviderAdapter().enforce_receipt_policy(
            attested_input,
            public_key=bundle["public_key"],
            expected_request_sha256="a" * 64,
            expected_attempt_id="att-untrusted",
            expected_manifest_sha256="b" * 64,
        )
        self.assertNotIn("receipt", accepted)
        self.assertNotIn("reported_physical_qpu", accepted)
        self.assertIsNone(accepted["noise_model_id"])
        self.res_validator.validate(accepted)
        self.assertTrue(accepted["physical_qpu_executed"])
        self.assertEqual(accepted["evidence_class"], "PHYSICAL_QPU")
        self.assertEqual(accepted["evidence_source"], "PROVIDER_JOB_RECEIPT")

        with self.assertRaises(ContractError):
            RemoteProviderAdapter().execute(_remote_req(requirements={"physical_qpu": True}), attempt_id="att-phys")

    def test_algorithm_confusion_forgery_and_hmac_secret_separation(self) -> None:
        req_sha = "a" * 64
        man_sha = "b" * 64
        counts = {"00": 32}
        ed_bundle = create_signed_receipt_bundle(
            req_sha,
            "att-alg-conf",
            man_sha,
            "emu-qpu-01",
            "job-ed",
            "cal-1",
            counts_sha256=_canonical_sha256(counts),
        )
        self.assertIsNone(ed_bundle["hmac_secret"])

        # Attacker only knows Ed25519 public_key and tries HMAC-SHA256 algorithm confusion
        forged_receipt = dict(ed_bundle["receipt"], verification_method="hmac-sha256")
        forged_receipt.pop("record_sha256", None)
        forged_receipt.pop("signature", None)
        canonical = _canonical_json_bytes(_signed_payload_fields(forged_receipt))
        forged_receipt["record_sha256"] = hashlib.sha256(canonical).hexdigest()
        forged_receipt["signature"] = hmac.new(
            bytes.fromhex(ed_bundle["public_key"]), canonical, hashlib.sha256
        ).hexdigest()

        v_forged = verify_provider_receipt(
            forged_receipt,
            public_key=ed_bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-alg-conf",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(v_forged["verified"])
        self.assertFalse(v_forged["physical_qpu_executed"])

        p_forged = enforce_receipt_policy(
            {
                "request_sha256": req_sha,
                "attempt_id": "att-alg-conf",
                "counts": counts,
                "shots": 32,
                "provider_job_id": "job-ed",
                "calibration_id": "cal-1",
                "receipt": forged_receipt,
            },
            public_key=ed_bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-alg-conf",
            expected_manifest_sha256=man_sha,
        )
        self.res_validator.validate(p_forged)
        self.assertEqual(p_forged["status"], "REJECTED")
        self.assertEqual(p_forged["evidence_class"], "UNVERIFIED_BACKEND_REPORT")
        self.assertFalse(p_forged["physical_qpu_executed"])
        self.assertEqual(p_forged["counts"], {})

        # Explicit HMAC-SHA256 bundle returns hmac_secret cleanly without reusing public_key
        hmac_bundle = create_signed_receipt_bundle(
            req_sha,
            "att-hmac-1",
            man_sha,
            "emu-qpu-01",
            "job-hmac",
            "cal-1",
            counts_sha256=_canonical_sha256(counts),
            verification_method="hmac-sha256",
            hmac_secret=os.urandom(32),
        )
        self.assertIsNone(hmac_bundle["public_key"])
        self.assertTrue(hmac_bundle["hmac_secret"])

        # Default ed25519 policy rejects hmac-sha256 receipt
        v_wrong_alg = verify_provider_receipt(
            hmac_bundle["receipt"],
            hmac_secret=hmac_bundle["hmac_secret"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-hmac-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(v_wrong_alg["verified"])
        self.assertFalse(v_wrong_alg["physical_qpu_executed"])

        # Missing hmac_secret fails closed even when hmac-sha256 is pinned
        v_no_secret = verify_provider_receipt(
            hmac_bundle["receipt"],
            public_key=hmac_bundle["hmac_secret"],
            expected_verification_method="hmac-sha256",
            expected_request_sha256=req_sha,
            expected_attempt_id="att-hmac-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertFalse(v_no_secret["verified"])
        self.assertFalse(v_no_secret["physical_qpu_executed"])

        # Correct hmac_secret with pinned hmac-sha256 succeeds
        v_hmac_ok = verify_provider_receipt(
            hmac_bundle["receipt"],
            hmac_secret=hmac_bundle["hmac_secret"],
            expected_verification_method="hmac-sha256",
            expected_request_sha256=req_sha,
            expected_attempt_id="att-hmac-1",
            expected_manifest_sha256=man_sha,
        )
        self.assertTrue(v_hmac_ok["verified"])
        self.assertTrue(v_hmac_ok["physical_qpu_executed"])

    def test_enforce_receipt_policy_digest_field_binding_and_terminal_immutability(self) -> None:
        req_sha = "c" * 64
        man_sha = "d" * 64
        real_counts = {"00": 16}
        bundle = create_signed_receipt_bundle(
            req_sha,
            "att-bind-1",
            man_sha,
            "emu-qpu-01",
            "job-bind-1",
            "cal-bind-1",
            counts_sha256=_canonical_sha256(real_counts),
        )

        # Mismatched counts, job_id, device_id, and calibration_id must all fail closed
        for bad_report in (
            {"counts": {"11": 16}, "shots": 16, "provider_job_id": "job-bind-1", "calibration_id": "cal-bind-1"},
            {"counts": real_counts, "shots": 16, "provider_job_id": "OTHER-JOB", "calibration_id": "cal-bind-1"},
            {"counts": real_counts, "shots": 16, "device_id": "OTHER-DEV", "calibration_id": "cal-bind-1"},
            {"counts": real_counts, "shots": 16, "provider_job_id": "job-bind-1", "calibration_id": "OTHER-CAL"},
        ):
            with self.subTest(bad_report=bad_report):
                report = dict(bad_report, request_sha256=req_sha, attempt_id="att-bind-1", receipt=bundle["receipt"])
                res = enforce_receipt_policy(
                    report,
                    public_key=bundle["public_key"],
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-bind-1",
                    expected_manifest_sha256=man_sha,
                )
                self.res_validator.validate(res)
                self.assertEqual(res["status"], "REJECTED")
                self.assertFalse(res["physical_qpu_executed"])
                self.assertEqual(res["counts"], {})

        # Terminal immutability: OUTCOME_UNKNOWN cannot be re-executed by poll() or execute()
        adapter = RemoteProviderAdapter()
        dropped = adapter.execute(_remote_req(request_id="g9a-drop-imm"), attempt_id="att-drop-imm", simulate_transport_drop=True)
        polled = adapter.poll(dropped["provider_job_id"])
        self.res_validator.validate(polled)
        self.assertEqual(polled["status"], "OUTCOME_UNKNOWN")
        self.assertEqual(polled["counts"], {})
        self.assertEqual(polled["shots"], 0)
        self.assertFalse(polled["physical_qpu_executed"])
        with self.assertRaises(ContractError):
            adapter.execute(_remote_req(request_id="g9a-drop-imm"), attempt_id="att-drop-imm")

        # Cancelled job cannot be overwritten by poll() or execute()
        sub_c = adapter.submit(_remote_req(request_id="g9a-cancel-imm"), attempt_id="att-cancel-imm")
        adapter.cancel(sub_c["provider_job_id"])
        polled_c = adapter.poll(sub_c["provider_job_id"])
        self.assertEqual(polled_c["status"], "CANCELLED")
        self.assertEqual(polled_c["counts"], {})
        self.assertFalse(polled_c["physical_qpu_executed"])
        with self.assertRaises(ContractError):
            adapter.execute(_remote_req(request_id="g9a-cancel-imm"), attempt_id="att-cancel-imm")

    def test_enforce_receipt_policy_shot_conservation_counts_required_and_zero_hmac(self) -> None:
        req_sha = "e" * 64
        man_sha = "f" * 64
        valid_counts = {"00": 32, "11": 32}

        # Omitted counts, empty counts + nonzero shots, zero-sum counts + shots=0, and omitted shots must fail closed
        cases = [
            (valid_counts, {"shots": 64}),  # omitted counts
            ({}, {"counts": {}, "shots": 64}),  # empty counts + shots=64
            ({"00": 0, "11": 0}, {"counts": {"00": 0, "11": 0}, "shots": 0}),  # zero-sum counts + shots=0
            (valid_counts, {"counts": valid_counts}),  # omitted shots
            (valid_counts, {"counts": valid_counts, "shots": 63}),  # shot mismatch
            ({"bad": 64}, {"counts": {"bad": 64}, "shots": 64}),  # non-bitstring key
        ]
        for signed_counts, report_fields in cases:
            with self.subTest(report_fields=report_fields):
                bundle = create_signed_receipt_bundle(
                    req_sha,
                    "att-counts-edge",
                    man_sha,
                    "emu-qpu-01",
                    "job-counts-edge",
                    "cal-edge",
                    counts_sha256=_canonical_sha256(signed_counts),
                )
                report = dict(
                    report_fields,
                    status="COMPLETED",
                    request_sha256=req_sha,
                    attempt_id="att-counts-edge",
                    receipt=bundle["receipt"],
                )
                res = enforce_receipt_policy(
                    report,
                    public_key=bundle["public_key"],
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-counts-edge",
                    expected_manifest_sha256=man_sha,
                )
                self.res_validator.validate(res)
                self.assertEqual(res["status"], "REJECTED")
                self.assertEqual(res["evidence_class"], "UNVERIFIED_BACKEND_REPORT")
                self.assertFalse(res["physical_qpu_executed"])
                self.assertEqual(res["counts"], {})
                self.assertEqual(res["shots"], 0)

        # All-zero HMAC-SHA256 secret (bytes or hex) must be rejected
        zero_secret = bytes(32)
        zero_bundle = create_signed_receipt_bundle(
            req_sha,
            "att-zero-hmac",
            man_sha,
            "emu-qpu-01",
            "job-zero-hmac",
            "cal-zero",
            counts_sha256=_canonical_sha256(valid_counts),
            verification_method="hmac-sha256",
            hmac_secret=os.urandom(32),
        )
        canonical = _canonical_json_bytes(_signed_payload_fields(zero_bundle["receipt"]))
        forged_zero_receipt = dict(
            zero_bundle["receipt"],
            signature=hmac.new(zero_secret, canonical, hashlib.sha256).hexdigest(),
        )
        for bad_secret in (zero_secret, zero_secret.hex()):
            v_zero = verify_provider_receipt(
                forged_zero_receipt,
                hmac_secret=bad_secret,
                expected_verification_method="hmac-sha256",
                expected_request_sha256=req_sha,
                expected_attempt_id="att-zero-hmac",
                expected_manifest_sha256=man_sha,
            )
            self.assertFalse(v_zero["verified"])
            self.assertFalse(v_zero["physical_qpu_executed"])

    def test_enforce_receipt_policy_backend_manifest_binding_and_schema_sanitization(self) -> None:
        req_sha = "1" * 64
        man_sha = "2" * 64
        counts = {"00": 32, "11": 32}
        bundle = create_signed_receipt_bundle(
            req_sha,
            "att-bind-sanitize",
            man_sha,
            "emu-qpu-01",
            "job-bind-sanitize",
            "cal-sanitize",
            backend_id="remote.qpu.emu",
            manifest_generation=3,
            counts_sha256=_canonical_sha256(counts),
        )

        # Spoofed backend_id or manifest_generation (including bool True==1) must be rejected
        for spoof in (
            {"backend_id": "vqpu.local", "manifest_generation": 3},
            {"backend_id": "remote.qpu.emu", "manifest_generation": 999},
            {"backend_id": "remote.qpu.emu", "manifest_generation": True},
            {"backend_id": None, "manifest_generation": 3},
        ):
            with self.subTest(spoof=spoof):
                report = dict(
                    spoof,
                    status="COMPLETED",
                    request_sha256=req_sha,
                    attempt_id="att-bind-sanitize",
                    counts=counts,
                    shots=64,
                    receipt=bundle["receipt"],
                )
                res = enforce_receipt_policy(
                    report,
                    public_key=bundle["public_key"],
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-bind-sanitize",
                    expected_manifest_sha256=man_sha,
                )
                self.res_validator.validate(res)
                self.assertEqual(res["status"], "REJECTED")
                self.assertFalse(res["physical_qpu_executed"])

        # Omitted backend_id/manifest_generation populates from receipt; malformed optional fields sanitize cleanly
        malformed_optional = {
            "provider_clock_domain": "BOGUS_DOMAIN",
            "controller_clock_domain": "BOGUS_CTRL",
            "device_timestamps": [
                "bad-entry",
                {"stage": "provider_submit", "clock_domain": "PROVIDER_REPORTED", "tick_ns": 100, "unit": "ns"},
            ],
            "transformations": [123, "valid_pass"],
            "started_at_utc": "not-a-datetime",
            "finished_at_utc": "2026-12-02",  # date-only lacks time/timezone
            "expectation_values": {"BAD": 99.0},
            "observable_counts": {"ZZ": {"bad": 1}},
            "exact_expectation_values": "not-a-dict",
            "exact_probabilities": {"00": 2.0},
            "expectation_sem": {"ZZ": -0.5},
            "measured_latency_ns": -10,
            "measured_jitter_ns": "bad",
            "controller_firmware_hash": 999,
            "configuration_hash": "x" * 200,
            "error": "not-a-dict",
            "seed_policy": {"kind": "BOGUS_SEED", "seed": -1},
        }
        verified_res = enforce_receipt_policy(
            dict(
                malformed_optional,
                status="COMPLETED",
                request_sha256=req_sha,
                attempt_id="att-bind-sanitize",
                counts=counts,
                shots=64,
                receipt=bundle["receipt"],
            ),
            public_key=bundle["public_key"],
            expected_request_sha256=req_sha,
            expected_attempt_id="att-bind-sanitize",
            expected_manifest_sha256=man_sha,
        )
        self.res_validator.validate(verified_res)
        self.assertEqual(verified_res["status"], "COMPLETED")
        self.assertTrue(verified_res["physical_qpu_executed"])
        self.assertEqual(verified_res["backend_id"], "remote.qpu.emu")
        self.assertEqual(verified_res["manifest_generation"], 3)
        self.assertIsNone(verified_res["provider_clock_domain"])
        self.assertIsNone(verified_res["controller_clock_domain"])
        self.assertEqual(len(verified_res["device_timestamps"]), 1)
        self.assertEqual(verified_res["transformations"], ["valid_pass"])
        self.assertEqual(verified_res["started_at_utc"], bundle["receipt"]["issued_at_utc"])
        self.assertEqual(verified_res["finished_at_utc"], bundle["receipt"]["issued_at_utc"])
        self.assertIsNone(verified_res["error"])

        rejected_res = enforce_receipt_policy(
            dict(
                malformed_optional,
                request_sha256=req_sha,
                attempt_id="att-bind-sanitize",
                counts=counts,
                shots=64,
            )
        )
        self.res_validator.validate(rejected_res)
        self.assertEqual(rejected_res["status"], "REJECTED")
        self.assertFalse(rejected_res["physical_qpu_executed"])
        self.assertIsNone(rejected_res["started_at_utc"])
        self.assertIsNone(rejected_res["finished_at_utc"])
        self.assertIsNone(rejected_res["provider_clock_domain"])
        self.assertEqual(rejected_res["transformations"], ["valid_pass"])
        self.assertEqual(len(rejected_res["device_timestamps"]), 1)

    def test_submit_duplicate_attempt_id_mismatched_request_rejected(self) -> None:
        adapter = RemoteProviderAdapter()
        sub = adapter.submit(_remote_req(request_id="g9a-dup-1"), attempt_id="att-dup-check")
        self.assertEqual(sub["status"], "PENDING")
        # Same request_sha256 is idempotent
        sub_same = adapter.submit(_remote_req(request_id="g9a-dup-1"), attempt_id="att-dup-check")
        self.assertEqual(sub_same["provider_job_id"], sub["provider_job_id"])
        # Different request_sha256 on same attempt_id must raise ContractError
        with self.assertRaises(ContractError):
            adapter.submit(_remote_req(request_id="g9a-dup-2", shots=64), attempt_id="att-dup-check")

    def test_enforce_receipt_policy_unhashable_and_non_rfc3339_sanitized(self) -> None:
        req_sha = "4" * 64
        man_sha = "5" * 64
        counts = {"00": 16, "11": 16}
        bundle = create_signed_receipt_bundle(
            req_sha,
            "att-unhashable-1",
            man_sha,
            "emu-qpu-01",
            "job-unhashable-1",
            "cal-unhashable-1",
            backend_id="remote.qpu.emu",
            counts_sha256=_canonical_sha256(counts),
        )

        unhashable_payloads = [
            {"service_clock_domain": ["HOST_MONOTONIC"]},
            {"controller_clock_domain": ["CONTROLLER_MONOTONIC"]},
            {"provider_clock_domain": {"bad": "PROVIDER_REPORTED"}},
            {"reported_evidence_class": ["PHYSICAL_QPU"]},
            {"seed_policy": {"kind": ["SEEDED_PRNG"], "seed": {"bad": 1}}},
            {
                "device_timestamps": [
                    {"stage": "s", "tick_ns": 1, "clock_domain": ["PROVIDER_REPORTED"], "unit": {"u": "ns"}},
                    {"name": "n", "value": 1, "unit": ["ns"], "clock_domain": {"cd": 1}, "source": "src"},
                    {"stage": "ok", "tick_ns": 5, "clock_domain": "PROVIDER_REPORTED", "unit": "ns"},
                ]
            },
            {"service_clock_domain": 123, "controller_clock_domain": True, "provider_clock_domain": 4.5},
        ]

        for extra in unhashable_payloads:
            with self.subTest(path="rejected", extra=extra):
                rejected = enforce_receipt_policy(
                    dict(extra, request_sha256=req_sha, attempt_id="att-unhashable-1", counts=counts, shots=32)
                )
                self.res_validator.validate(rejected)
                self.assertEqual(rejected["status"], "REJECTED")
                self.assertFalse(rejected["physical_qpu_executed"])
                self.assertEqual(rejected["counts"], {})

            with self.subTest(path="verified", extra=extra):
                verified = enforce_receipt_policy(
                    dict(
                        extra,
                        status="COMPLETED",
                        request_sha256=req_sha,
                        attempt_id="att-unhashable-1",
                        counts=counts,
                        shots=32,
                        receipt=bundle["receipt"],
                    ),
                    public_key=bundle["public_key"],
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-unhashable-1",
                    expected_manifest_sha256=man_sha,
                )
                self.res_validator.validate(verified)
                self.assertEqual(verified["status"], "COMPLETED")
                self.assertTrue(verified["physical_qpu_executed"])

        # Non-RFC-3339 strings must be rejected/normalized, while lowercase 'z' RFC-3339 is accepted
        for bad_ts in ("2026-12-02T00-00", "2026-W49-3T00:00:00Z", "2026-12-02T00:00:00Z\n"):
            with self.subTest(bad_ts=bad_ts):
                rej_ts = enforce_receipt_policy(
                    {
                        "request_sha256": req_sha,
                        "attempt_id": "att-unhashable-1",
                        "started_at_utc": bad_ts,
                        "finished_at_utc": bad_ts,
                    }
                )
                self.res_validator.validate(rej_ts)
                self.assertIsNone(rej_ts["started_at_utc"])
                self.assertIsNone(rej_ts["finished_at_utc"])

                ver_ts = enforce_receipt_policy(
                    {
                        "status": "COMPLETED",
                        "request_sha256": req_sha,
                        "attempt_id": "att-unhashable-1",
                        "counts": counts,
                        "shots": 32,
                        "started_at_utc": bad_ts,
                        "finished_at_utc": "2026-12-02t00:00:00z",
                        "receipt": bundle["receipt"],
                    },
                    public_key=bundle["public_key"],
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-unhashable-1",
                    expected_manifest_sha256=man_sha,
                )
                self.res_validator.validate(ver_ts)
                self.assertEqual(ver_ts["started_at_utc"], bundle["receipt"]["issued_at_utc"])
                self.assertEqual(ver_ts["finished_at_utc"], "2026-12-02t00:00:00z")

    def test_adapter_attempt_id_validation_and_degenerate_ed25519_pubkey_rejected(self) -> None:
        adapter = RemoteProviderAdapter()
        req = _remote_req(request_id="g9a-att-val")
        for bad_attempt_id in ("x" * 200, "", None, 123, "  att  ", "att\n1"):
            with self.subTest(bad_attempt_id=bad_attempt_id):
                with self.assertRaises(ContractError):
                    adapter.submit(req, attempt_id=bad_attempt_id)  # type: ignore[arg-type]
                with self.assertRaises(ContractError):
                    adapter.execute(req, attempt_id=bad_attempt_id)  # type: ignore[arg-type]

        req_sha = "6" * 64
        man_sha = "7" * 64
        counts = {"00": 16}
        template = create_signed_receipt_bundle(
            req_sha,
            "att-deg-ed",
            man_sha,
            "emu-qpu-01",
            "job-deg-ed",
            "cal-deg-ed",
            counts_sha256=_canonical_sha256(counts),
        )
        zero_sig_receipt = dict(template["receipt"], signature="00" * 64)
        degenerate_keys = [
            "00" * 32,
            "01" + "00" * 31,
            "ec" + "ff" * 31,
            "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
            "00" * 31 + "80",
            "01" + "00" * 30 + "80",
            "ec" + "ff" * 30 + "7f",
            "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
            "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
            "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        ]
        for bad_pub in degenerate_keys:
            with self.subTest(bad_pub=bad_pub[:16]):
                v = verify_provider_receipt(
                    zero_sig_receipt,
                    public_key=bad_pub,
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-deg-ed",
                    expected_manifest_sha256=man_sha,
                )
                self.assertFalse(v["verified"])
                self.assertFalse(v["physical_qpu_executed"])
                self.assertEqual(v["evidence_class"], "UNVERIFIED_BACKEND_REPORT")

                pol = enforce_receipt_policy(
                    {
                        "status": "COMPLETED",
                        "request_sha256": req_sha,
                        "attempt_id": "att-deg-ed",
                        "counts": counts,
                        "shots": 16,
                        "receipt": zero_sig_receipt,
                    },
                    public_key=bad_pub,
                    expected_request_sha256=req_sha,
                    expected_attempt_id="att-deg-ed",
                    expected_manifest_sha256=man_sha,
                )
                self.res_validator.validate(pol)
                self.assertEqual(pol["status"], "REJECTED")
                self.assertFalse(pol["physical_qpu_executed"])
                self.assertEqual(pol["counts"], {})


if __name__ == "__main__":
    unittest.main()
