"""Virtual QPU v1 controller enforcing qosys.exec.v1 and qosys.exec.result.v1 (G7.5)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contract import CONTRACT_VERSION, RESULT_VERSION, ContractError, ExecutionRequestV1
from .simulator import (
    compute_exact_probabilities,
    evaluate_observables,
    execute_statevector,
    sample_counts,
)


class VirtualQPUV1Controller:
    backend_id = "vqpu.local"
    backend_version = "0.2.0"
    evidence_class = "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING"
    evidence_source = "LOCAL_BACKEND_ALLOWLIST"
    calibration_snapshot = "vqpu-ideal-v1-2026-12-01"

    @staticmethod
    def capabilities() -> dict[str, Any]:
        return {
            "contract_version": CONTRACT_VERSION,
            "result_version": RESULT_VERSION,
            "backend_id": VirtualQPUV1Controller.backend_id,
            "backend_version": VirtualQPUV1Controller.backend_version,
            "evidence_class": VirtualQPUV1Controller.evidence_class,
            "max_qubits": 12,
            "native_operations": ["H", "X", "CX", "CZ", "SWAP", "RX", "RY", "RZ", "MEASURE_ALL"],
            "observables_supported": True,
            "mid_circuit_measurement": False,
            "physical_qpu": False,
            "noise_model": "none",
            "calibration_id": VirtualQPUV1Controller.calibration_snapshot,
        }

    def execute(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        request = ExecutionRequestV1.from_dict(raw_request)
        if request.backend != self.backend_id:
            raise ContractError(f"unsupported backend: {request.backend!r}")

        canonical = json.dumps(raw_request, sort_keys=True, separators=(",", ":"))
        request_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        started_ns = time.monotonic_ns()
        started_at_utc = datetime.now(timezone.utc).isoformat()

        state = execute_statevector(request.qubits, request.operations)

        counts: dict[str, int] = {}
        exact_probabilities: dict[str, float] | None = None
        if request.has_measure_all:
            counts = sample_counts(
                state,
                request.qubits,
                request.shots,
                request.seed,
                measurement_map=request.measurement_map,
            )
            exact_probabilities = compute_exact_probabilities(
                state,
                request.qubits,
                measurement_map=request.measurement_map,
            )

        exact_exp: dict[str, float] | None = None
        obs_counts: dict[str, dict[str, int]] | None = None
        finite_exp: dict[str, float] | None = None
        exp_sem: dict[str, float] | None = None
        if request.observables:
            exact_exp, obs_counts, finite_exp, exp_sem = evaluate_observables(
                state,
                request.qubits,
                request.observables,
                request.shots,
                request.seed,
            )

        finished_ns = time.monotonic_ns()
        finished_at_utc = datetime.now(timezone.utc).isoformat()

        result: dict[str, Any] = {
            "result_version": RESULT_VERSION,
            "request_id": request.request_id,
            "attempt_id": f"{request.request_id}-attempt-1",
            "status": "COMPLETED",
            "request_sha256": request_sha256,
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "manifest_generation": 1,
            "reported_evidence_class": self.evidence_class,
            "evidence_class": self.evidence_class,
            "evidence_source": self.evidence_source,
            "physical_qpu_executed": False,
            "provider_job_id": None,
            "shots": request.shots,
            "counts": counts,
            "seed_policy": {"kind": "SEEDED_PRNG", "seed": request.seed},
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "service_duration_ns": max(0, finished_ns - started_ns),
            "service_clock_domain": "HOST_MONOTONIC",
            "device_timestamps": [],
            "transformations": list(request.transformations),
            "calibration_id": self.calibration_snapshot,
            "noise_model_id": None,
            "evidence_attestation": None,
            "error": None,
        }
        if exact_probabilities is not None:
            result["exact_probabilities"] = exact_probabilities
        if finite_exp is not None and obs_counts is not None and exact_exp is not None and exp_sem is not None:
            result["expectation_values"] = finite_exp
            result["observable_counts"] = obs_counts
            result["exact_expectation_values"] = exact_exp
            result["expectation_sem"] = exp_sem
        return result

    execute_v1 = execute

    def execute_file(self, request_path: Path, output_path: Path) -> dict[str, Any]:
        raw_request = json.loads(request_path.read_text(encoding="utf-8"))
        result = self.execute(raw_request)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(output_path)
        return result


def execute_v1(raw_request: dict[str, Any]) -> dict[str, Any]:
    return VirtualQPUV1Controller().execute(raw_request)


def run_v1(raw_request: dict[str, Any]) -> dict[str, Any]:
    return execute_v1(raw_request)
