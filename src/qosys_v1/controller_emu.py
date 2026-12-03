"""G8a Emulated Open-Controller Driver (CONTROLLER_EMULATION) over qosys.qhal.v1.

Models QubiC 2.0, QICK, and QDMI open-controller protocol semantics on top of
the exact qosys.exec.v1 simulator while enforcing strict clock-domain separation
(HOST_MONOTONIC vs CONTROLLER_MONOTONIC), deterministic latency/jitter bounds,
and fail-closed pre-execution checks for calibration freshness, firmware/config
hashes, controller health, and execution deadlines.

Explicitly labeled CONTROLLER_EMULATION; never promotes to Tier 2 G8b HIL.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .contract import CONTRACT_VERSION, RESULT_VERSION, ContractError, ExecutionRequestV1, _validate_trimmed_id
from .executor import execute_v1

CONTROLLER_EMULATION_CLASS = "CONTROLLER_EMULATION"
CONTROLLER_EMULATION_SOURCE = "CONTROLLER_EMULATION_TRACE"
CONTROLLER_CLOCK_DOMAIN = "CONTROLLER_MONOTONIC"
SERVICE_CLOCK_DOMAIN = "HOST_MONOTONIC"
LIFECYCLE_STAGES = ("configure", "prepare", "arm", "execute", "readout")
TERMINAL_STATUSES = frozenset({"COMPLETED", "REJECTED", "FAILED", "TIMED_OUT", "CANCELLED", "OUTCOME_UNKNOWN"})


def _pick_override(explicit: Any, cfg: dict[str, Any], key: str, default: Any) -> Any:
    if explicit is not None:
        return explicit
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    return default


@dataclass(frozen=True)
class ControllerProfile:
    profile_id: str
    backend_id: str
    backend_version: str
    controller_firmware_hash: str
    configuration_hash: str
    controller_clock_frequency_hz: int
    calibration_id: str
    base_latency_ns: int
    jitter_bound_ns: int


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_utc_iso(value: str, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field_name} must be a non-empty ISO-8601 UTC string")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ContractError(f"{field_name} is not a valid ISO-8601 timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_PROFILES: dict[str, ControllerProfile] = {
    "qubic_emu": ControllerProfile(
        profile_id="qubic_emu",
        backend_id="qubic_emu",
        backend_version="2.0.0-emu",
        controller_firmware_hash=_sha256_text("qosys:g8a:qubic_emu:firmware:v2.0.0"),
        configuration_hash=_sha256_text("qosys:g8a:qubic_emu:config:v1"),
        controller_clock_frequency_hz=500_000_000,
        calibration_id="cal-qubic-emu-2026-12-02",
        base_latency_ns=180_000,
        jitter_bound_ns=8_500,
    ),
    "qick_emu": ControllerProfile(
        profile_id="qick_emu",
        backend_id="qick_emu",
        backend_version="1.3.0-emu",
        controller_firmware_hash=_sha256_text("qosys:g8a:qick_emu:firmware:v1.3.0"),
        configuration_hash=_sha256_text("qosys:g8a:qick_emu:config:v1"),
        controller_clock_frequency_hz=430_080_000,
        calibration_id="cal-qick-emu-2026-12-02",
        base_latency_ns=210_000,
        jitter_bound_ns=11_000,
    ),
    "qdmi_emu": ControllerProfile(
        profile_id="qdmi_emu",
        backend_id="qdmi_emu",
        backend_version="1.0.0-emu",
        controller_firmware_hash=_sha256_text("qosys:g8a:qdmi_emu:firmware:v1.0.0"),
        configuration_hash=_sha256_text("qosys:g8a:qdmi_emu:config:v1"),
        controller_clock_frequency_hz=250_000_000,
        calibration_id="cal-qdmi-emu-2026-12-02",
        base_latency_ns=260_000,
        jitter_bound_ns=14_000,
    ),
}


def _resolve_profile(profile: str) -> ControllerProfile:
    if not isinstance(profile, str) or not profile.strip():
        raise ContractError("controller profile must be a non-empty string")
    key = "qubic_emu" if profile == "controller.emu" else profile
    if key not in _PROFILES:
        raise ContractError(f"unsupported G8a controller profile: {profile!r}")
    return _PROFILES[key]


def validate_controller_timing(report: dict[str, Any]) -> None:
    """Validate CONTROLLER_MONOTONIC timestamps and host/controller clock separation."""
    if not isinstance(report, dict):
        raise ContractError("controller report must be a dict")

    service_domain = report.get("service_clock_domain")
    if service_domain == CONTROLLER_CLOCK_DOMAIN:
        raise ContractError("clock-domain conflation: service_clock_domain cannot be CONTROLLER_MONOTONIC")
    if service_domain is not None and service_domain not in {SERVICE_CLOCK_DOMAIN, "NONE"}:
        raise ContractError(f"invalid service_clock_domain: {service_domain!r}")

    ctrl_domain = report.get("controller_clock_domain")
    if ctrl_domain is not None and ctrl_domain != CONTROLLER_CLOCK_DOMAIN:
        raise ContractError(f"invalid controller_clock_domain: {ctrl_domain!r}")

    timestamps = report.get("device_timestamps")
    if not isinstance(timestamps, list) or not timestamps:
        raise ContractError("device_timestamps must be a non-empty list for controller timing validation")

    prev_tick: int | None = None
    for idx, entry in enumerate(timestamps):
        if not isinstance(entry, dict):
            raise ContractError(f"device_timestamps[{idx}] must be a dict")
        domain = entry.get("clock_domain")
        if domain != CONTROLLER_CLOCK_DOMAIN:
            raise ContractError(
                f"device_timestamps[{idx}] must use clock_domain={CONTROLLER_CLOCK_DOMAIN!r}, got {domain!r}"
            )
        raw_tick = entry.get("tick_ns", entry.get("value"))
        if type(raw_tick) is not int or raw_tick < 0:
            raise ContractError(f"device_timestamps[{idx}] tick_ns must be a non-negative integer")
        if prev_tick is not None and raw_tick <= prev_tick:
            raise ContractError(
                f"non-monotonic CONTROLLER_MONOTONIC tick_ns at index {idx}: {raw_tick} <= {prev_tick}"
            )
        prev_tick = raw_tick


verify_controller_report = validate_controller_timing
validate_controller_report = validate_controller_timing


class EmulatedOpenControllerDriver:
    """G8a Emulated Open-Controller driver (QubiC/QICK/QDMI semantics)."""

    def __init__(
        self,
        profile: str = "qubic_emu",
        *,
        manifest_generation: int = 1,
        calibration_valid_until: str = "2027-12-31T23:59:59+00:00",
    ) -> None:
        self._profile = _resolve_profile(profile)
        self._manifest_generation = manifest_generation
        self._calibration_id = self._profile.calibration_id
        self._calibration_valid_until = calibration_valid_until
        self._firmware_hash = self._profile.controller_firmware_hash
        self._configuration_hash = self._profile.configuration_hash
        self._health_status = "HEALTHY"
        self._expected_firmware_hash: str | None = None
        self._expected_configuration_hash: str | None = None
        self._default_deadline_ns: int | None = None
        self._controller_clock_ns = 1_000_000
        self._attempts: dict[str, dict[str, Any]] = {}
        self._attempt_seq = 0

    @property
    def profile(self) -> str:
        return self._profile.profile_id

    @property
    def backend_id(self) -> str:
        return self._profile.backend_id

    def capabilities(self) -> dict[str, Any]:
        return {
            "abi": "qosys.qhal.v1",
            "contract_version": CONTRACT_VERSION,
            "result_version": RESULT_VERSION,
            "profile": self._profile.profile_id,
            "backend_id": self._profile.backend_id,
            "backend_version": self._profile.backend_version,
            "evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_source": CONTROLLER_EMULATION_SOURCE,
            "physical_qpu": False,
            "clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "controller_clock_frequency_hz": self._profile.controller_clock_frequency_hz,
            "max_qubits": 12,
            "operations": ["H", "X", "CX", "CZ", "SWAP", "RX", "RY", "RZ", "MEASURE_ALL"],
            "observables_supported": True,
            "mid_circuit_measurement": False,
            "lifecycle_stages": list(LIFECYCLE_STAGES),
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "abi": "qosys.qhal.v1",
            "backend_id": self._profile.backend_id,
            "backend_version": self._profile.backend_version,
            "claimed_evidence_class": CONTROLLER_EMULATION_CLASS,
            "claimed_physical_qpu": False,
            "manifest_generation": self._manifest_generation,
            "max_qubits": 12,
            "operations": ["H", "X", "CX", "CZ", "SWAP", "RX", "RY", "RZ", "MEASURE_ALL"],
            "mid_circuit_measurement": False,
            "noise_model": "none",
            "clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "controller_clock_frequency_hz": self._profile.controller_clock_frequency_hz,
            "calibration_id": self._calibration_id,
            "calibration_valid_until": self._calibration_valid_until,
            "controller_firmware_hash": self._firmware_hash,
            "configuration_hash": self._configuration_hash,
            "health_status": self._health_status,
            "observables_supported": True,
        }

    def health(self) -> dict[str, Any]:
        return {
            "backend_id": self._profile.backend_id,
            "status": self._health_status,
            "clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "controller_clock_ns": self._controller_clock_ns,
            "controller_firmware_hash": self._firmware_hash,
            "configuration_hash": self._configuration_hash,
            "calibration_id": self._calibration_id,
            "calibration_valid_until": self._calibration_valid_until,
            "physical_qpu": False,
        }

    def configure(self, config: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if config is not None:
            if not isinstance(config, dict):
                raise ContractError("configure config must be a dict")
            merged.update(config)
        merged.update(kwargs)

        if "calibration_id" in merged and merged["calibration_id"] is not None:
            self._calibration_id = str(merged["calibration_id"])
        if "calibration_valid_until" in merged and merged["calibration_valid_until"] is not None:
            self._calibration_valid_until = str(merged["calibration_valid_until"])
        if "controller_firmware_hash" in merged and merged["controller_firmware_hash"] is not None:
            self._firmware_hash = str(merged["controller_firmware_hash"])
        if "configuration_hash" in merged and merged["configuration_hash"] is not None:
            self._configuration_hash = str(merged["configuration_hash"])
        if "expected_firmware_hash" in merged:
            self._expected_firmware_hash = merged["expected_firmware_hash"]
        if "expected_configuration_hash" in merged:
            self._expected_configuration_hash = merged["expected_configuration_hash"]
        if "health_override" in merged and merged["health_override"] is not None:
            self._health_status = str(merged["health_override"])
        if "health_status" in merged and merged["health_status"] is not None:
            self._health_status = str(merged["health_status"])
        if "deadline_ns" in merged:
            self._default_deadline_ns = merged["deadline_ns"]

        self._controller_clock_ns += 5_000
        return {
            "stage": "configure",
            "status": "CONFIGURED",
            "backend_id": self._profile.backend_id,
            "clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "tick_ns": self._controller_clock_ns,
            "controller_firmware_hash": self._firmware_hash,
            "configuration_hash": self._configuration_hash,
            "calibration_id": self._calibration_id,
            "calibration_valid_until": self._calibration_valid_until,
            "health_status": self._health_status,
        }

    def prepare(self, req: dict[str, Any], *, attempt_id: str) -> dict[str, Any]:
        attempt_id = _validate_trimmed_id(attempt_id, "attempt_id")
        if attempt_id in self._attempts:
            existing_status = self._attempts[attempt_id].get("status")
            raise ContractError(
                f"attempt_id {attempt_id!r} already exists with status {existing_status!r}; refusing prepare overwrite"
            )
        parsed = ExecutionRequestV1.from_dict(req, allow_physical_qpu=False)
        self._controller_clock_ns += 12_000
        entry = {
            "attempt_id": attempt_id,
            "request": parsed,
            "request_sha256": _canonical_sha256(req),
            "status": "PREPARED",
            "prepare_tick_ns": self._controller_clock_ns,
        }
        self._attempts[attempt_id] = entry
        return {
            "stage": "prepare",
            "attempt_id": attempt_id,
            "status": "PREPARED",
            "clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "tick_ns": self._controller_clock_ns,
        }

    def arm(self, attempt_id: str) -> dict[str, Any]:
        if attempt_id not in self._attempts:
            raise ContractError(f"cannot arm unknown attempt_id: {attempt_id!r}")
        if self._attempts[attempt_id].get("status") in TERMINAL_STATUSES:
            existing_status = self._attempts[attempt_id]["status"]
            raise ContractError(
                f"cannot arm terminal attempt_id {attempt_id!r} with status {existing_status!r}"
            )
        self._controller_clock_ns += 8_000
        self._attempts[attempt_id]["status"] = "ARMED"
        self._attempts[attempt_id]["arm_tick_ns"] = self._controller_clock_ns
        return {
            "stage": "arm",
            "attempt_id": attempt_id,
            "status": "ARMED",
            "clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "tick_ns": self._controller_clock_ns,
        }

    def readout(self, attempt_id: str) -> dict[str, Any]:
        record = self._attempts.get(attempt_id)
        if record is None or "result" not in record:
            raise ContractError(f"no completed or terminal readout recorded for attempt_id: {attempt_id!r}")
        return dict(record["result"])

    def abort(self, attempt_id: str) -> dict[str, Any]:
        record = self._attempts.get(attempt_id)
        if record is None:
            return {
                "attempt_id": attempt_id,
                "status": "ALREADY_TERMINAL",
                "physical_qpu_executed": False,
                "counts": {},
                "shots": 0,
            }
        prior_result = record.get("result")
        prior_status = record.get("status")
        if prior_status in TERMINAL_STATUSES or (
            prior_result is not None and prior_result.get("status") in TERMINAL_STATUSES
        ):
            return {
                "attempt_id": attempt_id,
                "status": "ALREADY_TERMINAL",
                "terminal_status": prior_result["status"] if prior_result is not None else prior_status,
                "physical_qpu_executed": False,
                "counts": {},
                "shots": 0,
            }
        self._controller_clock_ns += 4_000
        cancel_tick = self._controller_clock_ns
        source = f"{self._profile.backend_id}.controller_clock"
        timestamps: list[dict[str, Any]] = []
        if "prepare_tick_ns" in record:
            timestamps.append(
                {
                    "stage": "prepare",
                    "clock_domain": CONTROLLER_CLOCK_DOMAIN,
                    "tick_ns": int(record["prepare_tick_ns"]),
                    "unit": "ns",
                    "source": source,
                }
            )
        if "arm_tick_ns" in record:
            timestamps.append(
                {
                    "stage": "arm",
                    "clock_domain": CONTROLLER_CLOCK_DOMAIN,
                    "tick_ns": int(record["arm_tick_ns"]),
                    "unit": "ns",
                    "source": source,
                }
            )
        timestamps.append(
            {
                "stage": "readout",
                "clock_domain": CONTROLLER_CLOCK_DOMAIN,
                "tick_ns": cancel_tick,
                "unit": "ns",
                "source": source,
            }
        )
        req_obj = record.get("request")
        req_id = req_obj.request_id if isinstance(req_obj, ExecutionRequestV1) else "unknown"
        req_seed = req_obj.seed if isinstance(req_obj, ExecutionRequestV1) else None
        req_tx = list(req_obj.transformations) if isinstance(req_obj, ExecutionRequestV1) else []
        req_sha = str(record.get("request_sha256", "0" * 64))
        now_iso = datetime.now(timezone.utc).isoformat()
        cancelled_result: dict[str, Any] = {
            "result_version": RESULT_VERSION,
            "request_id": req_id,
            "attempt_id": attempt_id,
            "status": "CANCELLED",
            "request_sha256": req_sha,
            "backend_id": self._profile.backend_id,
            "backend_version": self._profile.backend_version,
            "manifest_generation": self._manifest_generation,
            "reported_evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_source": CONTROLLER_EMULATION_SOURCE,
            "physical_qpu_executed": False,
            "provider_job_id": None,
            "shots": 0,
            "counts": {},
            "seed_policy": {"kind": "SEEDED_PRNG", "seed": req_seed} if req_seed is not None else {"kind": "NOT_APPLICABLE", "seed": None},
            "started_at_utc": now_iso,
            "finished_at_utc": now_iso,
            "service_duration_ns": 0,
            "service_clock_domain": SERVICE_CLOCK_DOMAIN,
            "controller_clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "measured_latency_ns": max(0, cancel_tick - int(timestamps[0]["tick_ns"])),
            "measured_jitter_ns": 0,
            "controller_firmware_hash": self._firmware_hash,
            "configuration_hash": self._configuration_hash,
            "device_timestamps": timestamps,
            "transformations": req_tx,
            "calibration_id": self._calibration_id,
            "noise_model_id": None,
            "evidence_attestation": None,
            "error": None,
        }
        validate_controller_timing(cancelled_result)
        record["status"] = "CANCELLED"
        record["result"] = cancelled_result
        return dict(cancelled_result)

    def _compute_timing_trace(
        self,
        *,
        seed: int,
        attempt_id: str,
        request_sha256: str,
        op_count: int,
        shots: int,
    ) -> tuple[list[dict[str, Any]], int, int]:
        seed_material = f"{self._profile.profile_id}:{seed}:{attempt_id}:{request_sha256}".encode("utf-8")
        rng = random.Random(int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big"))

        tick_period_ns = max(1, round(1_000_000_000 / self._profile.controller_clock_frequency_hz))

        def _quantize(ns: int) -> int:
            ticks = max(1, (ns + tick_period_ns - 1) // tick_period_ns)
            return ticks * tick_period_ns

        jitter_ns = _quantize(rng.randint(0, self._profile.jitter_bound_ns))
        d_cfg = _quantize(12_000 + rng.randint(500, 3_000))
        d_prep = _quantize(18_000 + rng.randint(500, 4_000))
        d_arm = _quantize(8_000 + rng.randint(200, 2_000))
        d_exec = _quantize(self._profile.base_latency_ns + op_count * 650 + shots * 95 + jitter_ns)
        d_readout = _quantize(14_000 + shots * 40 + rng.randint(200, 1_500))

        t0 = self._controller_clock_ns + d_cfg
        t1 = t0 + d_prep
        t2 = t1 + d_arm
        t3 = t2 + d_exec
        t4 = t3 + d_readout
        self._controller_clock_ns = t4

        source = f"{self._profile.backend_id}.controller_clock"
        timestamps = [
            {"stage": "configure", "clock_domain": CONTROLLER_CLOCK_DOMAIN, "tick_ns": t0, "unit": "ns", "source": source},
            {"stage": "prepare", "clock_domain": CONTROLLER_CLOCK_DOMAIN, "tick_ns": t1, "unit": "ns", "source": source},
            {"stage": "arm", "clock_domain": CONTROLLER_CLOCK_DOMAIN, "tick_ns": t2, "unit": "ns", "source": source},
            {"stage": "execute", "clock_domain": CONTROLLER_CLOCK_DOMAIN, "tick_ns": t3, "unit": "ns", "source": source},
            {"stage": "readout", "clock_domain": CONTROLLER_CLOCK_DOMAIN, "tick_ns": t4, "unit": "ns", "source": source},
        ]
        measured_latency_ns = t4 - t0
        return timestamps, measured_latency_ns, jitter_ns

    def _build_failure_result(
        self,
        *,
        request: ExecutionRequestV1,
        request_sha256: str,
        attempt_id: str,
        status: str,
        error_code: str,
        error_message: str,
        timestamps: list[dict[str, Any]],
        measured_latency_ns: int,
        measured_jitter_ns: int,
        now_iso: str,
    ) -> dict[str, Any]:
        result = {
            "result_version": RESULT_VERSION,
            "request_id": request.request_id,
            "attempt_id": attempt_id,
            "status": status,
            "request_sha256": request_sha256,
            "backend_id": self._profile.backend_id,
            "backend_version": self._profile.backend_version,
            "manifest_generation": self._manifest_generation,
            "reported_evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_source": CONTROLLER_EMULATION_SOURCE,
            "physical_qpu_executed": False,
            "provider_job_id": None,
            "shots": 0,
            "counts": {},
            "seed_policy": {"kind": "SEEDED_PRNG", "seed": request.seed},
            "started_at_utc": now_iso,
            "finished_at_utc": now_iso,
            "service_duration_ns": 1,
            "service_clock_domain": SERVICE_CLOCK_DOMAIN,
            "controller_clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "measured_latency_ns": measured_latency_ns,
            "measured_jitter_ns": measured_jitter_ns,
            "controller_firmware_hash": self._firmware_hash,
            "configuration_hash": self._configuration_hash,
            "device_timestamps": timestamps,
            "transformations": list(request.transformations),
            "calibration_id": self._calibration_id,
            "noise_model_id": None,
            "evidence_attestation": None,
            "error": {"code": error_code, "message": error_message},
        }
        validate_controller_timing(result)
        self._attempts[attempt_id] = {"status": status, "result": result}
        return result

    def execute(
        self,
        req: dict[str, Any],
        *,
        attempt_id: str | None = None,
        calibration_valid_until: str | None = None,
        expected_firmware_hash: str | None = None,
        expected_configuration_hash: str | None = None,
        health_override: str | None = None,
        deadline_ns: int | None = None,
        controller_config: dict[str, Any] | None = None,
        now_utc: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        cfg = dict(controller_config) if isinstance(controller_config, dict) else {}
        eff_cal_valid_until = _pick_override(
            calibration_valid_until, cfg, "calibration_valid_until", self._calibration_valid_until
        )
        eff_exp_fw = _pick_override(
            expected_firmware_hash, cfg, "expected_firmware_hash", self._expected_firmware_hash
        )
        eff_exp_cfg = _pick_override(
            expected_configuration_hash, cfg, "expected_configuration_hash", self._expected_configuration_hash
        )
        eff_health = _pick_override(health_override, cfg, "health_override", self._health_status)
        eff_deadline = _pick_override(deadline_ns, cfg, "deadline_ns", self._default_deadline_ns)

        clean_req = dict(req)
        clean_req.pop("controller_config", None)
        request = ExecutionRequestV1.from_dict(clean_req, allow_physical_qpu=False)
        request_sha256 = _canonical_sha256(clean_req)

        if attempt_id is None:
            self._attempt_seq += 1
            attempt_id = f"{request.request_id}-g8a-attempt-{self._attempt_seq}"
        else:
            attempt_id = _validate_trimmed_id(attempt_id, "attempt_id")
            if attempt_id in self._attempts:
                existing_status = self._attempts[attempt_id].get("status")
                raise ContractError(
                    f"attempt_id {attempt_id!r} already exists with status {existing_status!r}; refusing overwrite"
                )

        now_dt = _parse_utc_iso(now_utc, "now_utc") if now_utc is not None else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        timestamps, measured_latency_ns, measured_jitter_ns = self._compute_timing_trace(
            seed=request.seed,
            attempt_id=attempt_id,
            request_sha256=request_sha256,
            op_count=len(request.operations),
            shots=request.shots,
        )
        pre_arm_timestamps = timestamps[:2]
        pre_arm_latency = max(1, pre_arm_timestamps[-1]["tick_ns"] - pre_arm_timestamps[0]["tick_ns"])

        if isinstance(eff_cal_valid_until, str) and not eff_cal_valid_until.strip():
            return self._build_failure_result(
                request=request,
                request_sha256=request_sha256,
                attempt_id=attempt_id,
                status="REJECTED",
                error_code="STALE_MANIFEST",
                error_message="Empty calibration_valid_until; refusing pre-arm execution (STALE_MANIFEST)",
                timestamps=pre_arm_timestamps,
                measured_latency_ns=pre_arm_latency,
                measured_jitter_ns=0,
                now_iso=now_iso,
            )

        valid_until_dt = _parse_utc_iso(eff_cal_valid_until, "calibration_valid_until")
        if valid_until_dt <= now_dt:
            return self._build_failure_result(
                request=request,
                request_sha256=request_sha256,
                attempt_id=attempt_id,
                status="REJECTED",
                error_code="STALE_MANIFEST",
                error_message=f"Calibration expired at {eff_cal_valid_until}; refusing pre-arm execution (STALE_MANIFEST)",
                timestamps=pre_arm_timestamps,
                measured_latency_ns=pre_arm_latency,
                measured_jitter_ns=0,
                now_iso=now_iso,
            )

        if eff_exp_fw is not None and eff_exp_fw != self._firmware_hash:
            return self._build_failure_result(
                request=request,
                request_sha256=request_sha256,
                attempt_id=attempt_id,
                status="REJECTED",
                error_code="FIRMWARE_HASH_MISMATCH",
                error_message="Controller firmware hash does not match expected digest",
                timestamps=pre_arm_timestamps,
                measured_latency_ns=pre_arm_latency,
                measured_jitter_ns=0,
                now_iso=now_iso,
            )

        if eff_exp_cfg is not None and eff_exp_cfg != self._configuration_hash:
            return self._build_failure_result(
                request=request,
                request_sha256=request_sha256,
                attempt_id=attempt_id,
                status="REJECTED",
                error_code="CONFIGURATION_HASH_MISMATCH",
                error_message="Controller configuration hash does not match expected digest",
                timestamps=pre_arm_timestamps,
                measured_latency_ns=pre_arm_latency,
                measured_jitter_ns=0,
                now_iso=now_iso,
            )

        if eff_health != "HEALTHY":
            return self._build_failure_result(
                request=request,
                request_sha256=request_sha256,
                attempt_id=attempt_id,
                status="REJECTED",
                error_code="CONTROLLER_DEGRADED",
                error_message=f"Controller health is {eff_health!r}; refusing nominal execution",
                timestamps=pre_arm_timestamps,
                measured_latency_ns=pre_arm_latency,
                measured_jitter_ns=0,
                now_iso=now_iso,
            )

        if eff_deadline is not None:
            if type(eff_deadline) is not int or eff_deadline < 0:
                raise ContractError("deadline_ns must be a non-negative integer")
            if eff_deadline < measured_latency_ns:
                return self._build_failure_result(
                    request=request,
                    request_sha256=request_sha256,
                    attempt_id=attempt_id,
                    status="TIMED_OUT",
                    error_code="TIMEOUT",
                    error_message=f"Controller deadline {eff_deadline} ns < emulated latency {measured_latency_ns} ns",
                    timestamps=timestamps[:3],
                    measured_latency_ns=max(1, timestamps[2]["tick_ns"] - timestamps[0]["tick_ns"]),
                    measured_jitter_ns=measured_jitter_ns,
                    now_iso=now_iso,
                )

        delegated_req = dict(clean_req, backend="vqpu.local")
        sim_res = execute_v1(delegated_req)

        attestation_payload = {
            "attempt_id": attempt_id,
            "backend_id": self._profile.backend_id,
            "calibration_id": self._calibration_id,
            "configuration_hash": self._configuration_hash,
            "controller_firmware_hash": self._firmware_hash,
            "device_timestamps": timestamps,
            "request_sha256": request_sha256,
        }
        record_sha256 = _canonical_sha256(attestation_payload)

        result: dict[str, Any] = {
            "result_version": RESULT_VERSION,
            "request_id": request.request_id,
            "attempt_id": attempt_id,
            "status": "COMPLETED",
            "request_sha256": request_sha256,
            "backend_id": self._profile.backend_id,
            "backend_version": self._profile.backend_version,
            "manifest_generation": self._manifest_generation,
            "reported_evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_class": CONTROLLER_EMULATION_CLASS,
            "evidence_source": CONTROLLER_EMULATION_SOURCE,
            "physical_qpu_executed": False,
            "provider_job_id": None,
            "shots": sim_res["shots"],
            "counts": sim_res["counts"],
            "seed_policy": sim_res["seed_policy"],
            "started_at_utc": sim_res["started_at_utc"],
            "finished_at_utc": sim_res["finished_at_utc"],
            "service_duration_ns": max(1, int(sim_res["service_duration_ns"])),
            "service_clock_domain": SERVICE_CLOCK_DOMAIN,
            "controller_clock_domain": CONTROLLER_CLOCK_DOMAIN,
            "measured_latency_ns": measured_latency_ns,
            "measured_jitter_ns": measured_jitter_ns,
            "controller_firmware_hash": self._firmware_hash,
            "configuration_hash": self._configuration_hash,
            "device_timestamps": timestamps,
            "transformations": list(sim_res["transformations"]),
            "calibration_id": self._calibration_id,
            "noise_model_id": None,
            "evidence_attestation": {
                "authority_id": "qosys-g8a-controller-emu",
                "device_id": self._profile.backend_id,
                "record_sha256": record_sha256,
                "verification_method": "controller_emulation_trace",
                "verified_at_utc": sim_res["finished_at_utc"],
            },
            "error": None,
        }
        for optional_key in (
            "exact_probabilities",
            "expectation_values",
            "observable_counts",
            "exact_expectation_values",
            "expectation_sem",
        ):
            if optional_key in sim_res:
                result[optional_key] = sim_res[optional_key]

        validate_controller_timing(result)
        self._attempts[attempt_id] = {"status": "COMPLETED", "result": result}
        return result


OpenControllerEmulator = EmulatedOpenControllerDriver
G8aControllerDriver = EmulatedOpenControllerDriver

__all__ = [
    "CONTROLLER_CLOCK_DOMAIN",
    "CONTROLLER_EMULATION_CLASS",
    "CONTROLLER_EMULATION_SOURCE",
    "ControllerProfile",
    "EmulatedOpenControllerDriver",
    "G8aControllerDriver",
    "OpenControllerEmulator",
    "validate_controller_report",
    "validate_controller_timing",
    "verify_controller_report",
]
