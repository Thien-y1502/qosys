"""G5 reference QHAL/qexecd boundary for the named noisy-vQPU profile.

Both sides execute in one Python process for this reference model. The module
models the wire and trust checks; it does not implement OS process isolation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .contract import ContractError, Operation, fields, integer
from .noise import DepolarizingPauliNoise, SimulationFault, sample_noisy_counts


EXEC_VERSION = "qosys.exec.noise.v1"
QHAL_VERSION = "qosys.qhal.noise.v1"
RESULT_VERSION = "qosys.exec.noise.result.v1"
BACKEND_ID = "vqpu.noise.local"
EVIDENCE_CLASS = "NOISE_MODEL_SIMULATION"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


@dataclass(frozen=True)
class NoiseExecutionRequest:
    request_id: str
    qubits: int
    shots: int
    noise_seed: int
    measurement_seed: int
    noise_model_sha256: str
    program: tuple[Operation, ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any], profile: DepolarizingPauliNoise) -> "NoiseExecutionRequest":
        fields(
            value,
            {
                "contract_version", "request_id", "backend", "qubits", "shots",
                "noise_seed", "measurement_seed", "noise_model_sha256", "program",
            },
            "noisy execution request",
        )
        if value.get("contract_version") != EXEC_VERSION:
            raise ContractError("unsupported or missing noisy execution contract_version")
        if value.get("backend") != BACKEND_ID:
            raise ContractError("unsupported noisy execution backend")
        request_id = value.get("request_id")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ContractError("request_id must contain 1..128 characters")
        if request_id != request_id.strip() or any(ord(c) < 32 or ord(c) == 127 for c in request_id):
            raise ContractError("request_id contains forbidden whitespace/control characters")
        try:
            request_id.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ContractError("request_id must contain valid Unicode scalar values") from error
        qubits = integer(value.get("qubits"), "qubits")
        shots = integer(value.get("shots"), "shots")
        noise_seed = integer(value.get("noise_seed"), "noise_seed")
        measurement_seed = integer(value.get("measurement_seed"), "measurement_seed")
        if not 1 <= qubits <= 12:
            raise ContractError("qubits must be in 1..12")
        if not 1 <= shots <= 100_000:
            raise ContractError("shots must be in 1..100000")
        for name, seed in (("noise_seed", noise_seed), ("measurement_seed", measurement_seed)):
            if not 0 <= seed <= (1 << 64) - 1:
                raise ContractError(f"{name} must be an unsigned 64-bit integer")
        profile_digest = sha256_json(profile.to_dict())
        if value.get("noise_model_sha256") != profile_digest:
            raise ContractError("request noise_model_sha256 does not match the selected profile")
        raw_program = value.get("program")
        if not isinstance(raw_program, list) or not raw_program or len(raw_program) > 10_000:
            raise ContractError("program must be a non-empty array of at most 10000 operations")
        program = tuple(Operation.from_dict(operation) for operation in raw_program)
        if program[-1].gate != "MEASURE_ALL" or any(
            operation.gate == "MEASURE_ALL" for operation in program[:-1]
        ):
            raise ContractError("program must end with exactly one terminal MEASURE_ALL")
        if any(target >= qubits for operation in program for target in operation.targets):
            raise ContractError("operation addresses a qubit outside the request")
        if shots * len(program) * (1 << qubits) > 20_000_000:
            raise ContractError("request exceeds the 20000000 amplitude-update bound")
        return cls(
            request_id, qubits, shots, noise_seed, measurement_seed,
            profile_digest, program,
        )


class LocalNoiseQDriver:
    """QDriver reference implementation; all its report fields are claims."""

    def __init__(
        self,
        profile: DepolarizingPauliNoise,
        *,
        backend_version: str = "0.1.0",
        manifest_generation: int = 1,
    ) -> None:
        if not isinstance(profile, DepolarizingPauliNoise):
            raise ContractError("profile must be a DepolarizingPauliNoise")
        if not isinstance(backend_version, str) or not backend_version:
            raise ContractError("backend_version must be a non-empty string")
        if type(manifest_generation) is not int or not 0 <= manifest_generation <= (1 << 64) - 1:
            raise ContractError("manifest_generation must be an unsigned 64-bit integer")
        self.profile = profile
        self.backend_version = backend_version
        self.manifest_generation = manifest_generation

    def manifest(self) -> dict[str, Any]:
        model = self.profile.to_dict()
        return {
            "abi": QHAL_VERSION,
            "backend_id": BACKEND_ID,
            "backend_version": self.backend_version,
            "manifest_generation": self.manifest_generation,
            "evidence_class": EVIDENCE_CLASS,
            "physical_qpu": False,
            "max_qubits": 12,
            "operations": ["H", "X", "CX", "MEASURE_ALL"],
            "noise_model": model,
            "noise_model_sha256": sha256_json(model),
        }

    def execute(
        self,
        raw_request: dict[str, Any],
        attempt_id: str,
        *,
        fault_at_operation: int | None = None,
    ) -> dict[str, Any]:
        request = NoiseExecutionRequest.from_dict(raw_request, self.profile)
        if not isinstance(attempt_id, str) or not 1 <= len(attempt_id) <= 128:
            raise ContractError("attempt_id must contain 1..128 characters")
        manifest = self.manifest()
        request_digest = sha256_json(raw_request)
        try:
            counts = sample_noisy_counts(
                request.qubits,
                request.program,
                request.shots,
                self.profile,
                noise_seed=request.noise_seed,
                measurement_seed=request.measurement_seed,
                fault_at_operation=fault_at_operation,
            )
            status = "COMPLETED"
            shots = request.shots
            error = None
        except SimulationFault as fault:
            counts = {}
            status = "FAILED"
            shots = 0
            error = {"code": "INJECTED_BACKEND_FAULT", "message": str(fault)}
        return {
            "abi": QHAL_VERSION,
            "request_id": request.request_id,
            "attempt_id": attempt_id,
            "status": status,
            "request_sha256": request_digest,
            "backend_id": BACKEND_ID,
            "backend_version": self.backend_version,
            "manifest_generation": self.manifest_generation,
            "reported_evidence_class": EVIDENCE_CLASS,
            "reported_physical_qpu": False,
            "noise_model_sha256": manifest["noise_model_sha256"],
            "shots": shots,
            "counts": counts,
            "noise_seed": request.noise_seed,
            "measurement_seed": request.measurement_seed,
            "error": error,
        }


@dataclass(frozen=True)
class NoiseTrustPolicy:
    """qexecd local allowlist; digest must be provisioned independently."""

    backend_id: str
    backend_version: str
    manifest_sha256: str

    def validate(
        self,
        raw_request: dict[str, Any],
        manifest: dict[str, Any],
        report: dict[str, Any],
        profile: DepolarizingPauliNoise,
        expected_attempt_id: str,
    ) -> dict[str, Any]:
        expected_manifest_hash = sha256_json(manifest)
        if expected_manifest_hash != self.manifest_sha256:
            raise ContractError("manifest digest is not present in the qexecd allowlist")
        expected_model_hash = sha256_json(profile.to_dict())
        if (
            manifest.get("abi") != QHAL_VERSION
            or manifest.get("backend_id") != self.backend_id
            or manifest.get("backend_version") != self.backend_version
            or manifest.get("evidence_class") != EVIDENCE_CLASS
            or manifest.get("physical_qpu") is not False
            or manifest.get("max_qubits") != 12
            or manifest.get("operations") != ["H", "X", "CX", "MEASURE_ALL"]
            or manifest.get("noise_model_sha256") != expected_model_hash
            or manifest.get("noise_model") != profile.to_dict()
        ):
            raise ContractError("backend manifest does not match the trusted noisy-vQPU profile")
        request = NoiseExecutionRequest.from_dict(raw_request, profile)
        expected_request_hash = sha256_json(raw_request)
        if (
            report.get("abi") != QHAL_VERSION
            or report.get("request_id") != request.request_id
            or report.get("attempt_id") != expected_attempt_id
            or report.get("request_sha256") != expected_request_hash
            or report.get("backend_id") != self.backend_id
            or report.get("backend_version") != self.backend_version
            or report.get("manifest_generation") != manifest.get("manifest_generation")
            or report.get("reported_evidence_class") != EVIDENCE_CLASS
            or report.get("reported_physical_qpu") is not False
            or report.get("noise_model_sha256") != expected_model_hash
        ):
            raise ContractError("QDriver report identity, claim or profile binding mismatch")

        status = report.get("status")
        counts = report.get("counts")
        shots = report.get("shots")
        error = report.get("error")
        if status == "COMPLETED":
            if not isinstance(counts, dict) or type(shots) is not int or shots != request.shots:
                raise ContractError("completed report has invalid counts or shot total")
            if sum(counts.values()) != shots:
                raise ContractError("completed report violates shot conservation")
            if any(
                not isinstance(bitstring, str)
                or len(bitstring) != request.qubits
                or set(bitstring) - {"0", "1"}
                or type(count) is not int
                or count <= 0
                for bitstring, count in counts.items()
            ):
                raise ContractError("completed report contains invalid measurement counts")
            if error is not None:
                raise ContractError("completed report must not contain an error")
        elif status in {"FAILED", "REJECTED"}:
            if shots != 0 or counts != {} or not isinstance(error, dict):
                raise ContractError("failed report must preserve no partial counts and include an error")
        else:
            raise ContractError("unsupported terminal status in noisy-vQPU report")

        attestation = {
            "authority_id": "qexecd.local.noise-allowlist",
            "manifest_sha256": expected_manifest_hash,
            "report_sha256": sha256_json(report),
        }
        return {
            "result_version": RESULT_VERSION,
            "request_id": request.request_id,
            "attempt_id": expected_attempt_id,
            "status": status,
            "request_sha256": expected_request_hash,
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "manifest_generation": manifest["manifest_generation"],
            "evidence_class": EVIDENCE_CLASS,
            "evidence_source": "LOCAL_NOISE_PROFILE_ALLOWLIST",
            "physical_qpu_executed": False,
            "noise_model_sha256": expected_model_hash,
            "shots": shots,
            "counts": dict(counts),
            "noise_seed": request.noise_seed,
            "measurement_seed": request.measurement_seed,
            "attestation": attestation,
            "error": error,
        }
