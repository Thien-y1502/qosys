"""Virtual controller that enforces the QOSys G2 execution contract."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contract import CONTRACT_VERSION, ExecutionRequest
from .simulator import execute_statevector, sample_counts


class VirtualQPUController:
    backend_id = "vqpu.local"
    backend_version = "0.1.0"
    evidence_class = "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING"
    calibration_snapshot = "vqpu-ideal-2026-10-12"

    @staticmethod
    def capabilities() -> dict[str, Any]:
        return {
            "backend_id": VirtualQPUController.backend_id,
            "backend_version": VirtualQPUController.backend_version,
            "evidence_class": VirtualQPUController.evidence_class,
            "max_qubits": 12,
            "native_operations": ["H", "X", "CX", "MEASURE_ALL"],
            "mid_circuit_measurement": False,
            "physical_qpu": False,
            "noise_model": "none",
            "calibration_snapshot": VirtualQPUController.calibration_snapshot,
        }

    def execute(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        canonical = json.dumps(raw_request, sort_keys=True, separators=(",", ":"))
        request_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        request = ExecutionRequest.from_dict(raw_request)
        started = datetime.now(timezone.utc)
        state = execute_statevector(request.qubits, request.operations)
        counts = sample_counts(state, request.qubits, request.shots, request.seed)
        finished = datetime.now(timezone.utc)
        probability_vector = {
            format(index, f"0{request.qubits}b"): probability
            for index, amplitude in enumerate(state)
            if (probability := abs(amplitude) ** 2) > 1e-15
        }
        return {
            "contract_version": CONTRACT_VERSION,
            "request_id": request.request_id,
            "status": "COMPLETED",
            "counts": counts,
            "exact_probabilities": probability_vector,
            "metadata": {
                "request_sha256": request_hash,
                "backend": self.capabilities(),
                "shots": request.shots,
                "seed": request.seed,
                "started_at_utc": started.isoformat(),
                "finished_at_utc": finished.isoformat(),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "semantic_downgrade": False,
                "physical_qpu_executed": False,
            },
        }

    def execute_file(self, request_path: Path, output_path: Path) -> dict[str, Any]:
        raw_request = json.loads(request_path.read_text(encoding="utf-8"))
        result = self.execute(raw_request)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(output_path)
        return result
