"""G9a Remote Provider Adapter & Cryptographic Receipt Verifier (REMOTE_PROTOCOL_EMULATION).

Enforces the invariant that physical_qpu_executed=true is permitted ONLY when a
genuine cryptographic receipt (Ed25519 by default; optional HMAC-SHA256) bound to
canonical request, attempt, manifest, device, job, and calibration digests is
verified against a trust anchor. Remote protocol emulation runs are labeled
REMOTE_PROTOCOL_EMULATION with physical_qpu_executed=false, and transport drops
surface OUTCOME_UNKNOWN without silent resubmission or fabricated counts.

Never stores or emits PEM private-key headers; keys and signatures are raw hex.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from .contract import RESULT_VERSION, ContractError, ExecutionRequestV1, _validate_trimmed_id
from .executor import execute_v1

REMOTE_EMULATION_CLASS = "REMOTE_PROTOCOL_EMULATION"
REMOTE_EMULATION_SOURCE = "REMOTE_EMULATION_ADAPTER"
PHYSICAL_QPU_CLASS = "PHYSICAL_QPU"
PROVIDER_RECEIPT_SOURCE = "PROVIDER_JOB_RECEIPT"
UNVERIFIED_CLASS = "UNVERIFIED_BACKEND_REPORT"
SERVICE_CLOCK_DOMAIN = "HOST_MONOTONIC"
PROVIDER_CLOCK_DOMAIN = "PROVIDER_REPORTED"
TERMINAL_STATUSES = frozenset({"COMPLETED", "CANCELLED", "REJECTED", "FAILED", "TIMED_OUT", "OUTCOME_UNKNOWN"})
_ALLOWED_VERIFICATION_METHODS = frozenset({"ed25519", "hmac-sha256"})
_REPORTED_EVIDENCE_CLASSES = frozenset(
    {
        "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
        "NOISE_MODEL_SIMULATION",
        "CONTROLLER_EMULATION",
        "CONTROLLER_HIL",
        "REMOTE_PROTOCOL_EMULATION",
        "PHYSICAL_QPU",
    }
)
_SEED_POLICY_KINDS = frozenset({"SEEDED_PRNG", "HARDWARE_RNG", "PROVIDER_DEFINED", "NOT_APPLICABLE"})
_BITSTRING_RE = re.compile(r"^[01]{1,12}$")
_PAULI_KEY_RE = re.compile(r"^[IXYZ]{1,12}$")
_RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})\Z")
_UNSET: Any = object()
_ED25519_P = (1 << 255) - 19
_ED25519_D = (-121665 * pow(121666, _ED25519_P - 2, _ED25519_P)) % _ED25519_P
_ED25519_SQRT_M1 = pow(2, (_ED25519_P - 1) // 4, _ED25519_P)
_DEGENERATE_ED25519_PUBKEYS = frozenset(
    bytes.fromhex(h)
    for h in (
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
    )
)
_U64_MAX = (1 << 64) - 1
_MAX_SHOTS = 1_000_000_000
_ALLOWED_DEVICE_TS_UNITS_A = frozenset({"tick", "ns", "us", "ms", "s", "provider_label"})
_ALLOWED_DEVICE_TS_UNITS_B = frozenset({"ns", "tick"})
_ALLOWED_DEVICE_TS_CLOCK_DOMAINS = frozenset({"CONTROLLER_MONOTONIC", "PROVIDER_REPORTED"})
_ALLOWED_RESULT_V1_KEYS = frozenset(
    {
        "result_version",
        "request_id",
        "attempt_id",
        "status",
        "request_sha256",
        "backend_id",
        "backend_version",
        "manifest_generation",
        "reported_evidence_class",
        "evidence_class",
        "evidence_source",
        "physical_qpu_executed",
        "provider_job_id",
        "shots",
        "counts",
        "exact_probabilities",
        "expectation_values",
        "observable_counts",
        "exact_expectation_values",
        "expectation_sem",
        "seed_policy",
        "started_at_utc",
        "finished_at_utc",
        "service_duration_ns",
        "service_clock_domain",
        "controller_clock_domain",
        "provider_clock_domain",
        "device_timestamps",
        "measured_latency_ns",
        "measured_jitter_ns",
        "controller_firmware_hash",
        "configuration_hash",
        "transformations",
        "calibration_id",
        "noise_model_id",
        "evidence_attestation",
        "error",
    }
)


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _parse_utc_iso(value: str, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty ISO-8601 UTC timestamp")
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ContractError(f"{name} is invalid ISO-8601 UTC timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_valid_iso_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not _RFC3339_RE.fullmatch(value):
        return False
    try:
        _parse_utc_iso(value, "timestamp")
        return True
    except ContractError:
        return False


def _is_valid_device_timestamp(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    keys = set(entry.keys())
    if keys == {"name", "value", "unit", "clock_domain", "source"}:
        name = entry["name"]
        val = entry["value"]
        unit = entry["unit"]
        cd = entry["clock_domain"]
        src = entry["source"]
        if not isinstance(name, str) or not (1 <= len(name) <= 64):
            return False
        if not ((isinstance(val, str) and len(val) <= 256) or (type(val) is int)):
            return False
        if not isinstance(unit, str) or unit not in _ALLOWED_DEVICE_TS_UNITS_A:
            return False
        if not isinstance(cd, str) or cd not in _ALLOWED_DEVICE_TS_CLOCK_DOMAINS:
            return False
        if not isinstance(src, str) or not (1 <= len(src) <= 128):
            return False
        return True
    if {"stage", "tick_ns", "clock_domain"}.issubset(keys) and keys.issubset(
        {"stage", "tick_ns", "clock_domain", "unit", "source"}
    ):
        stage = entry["stage"]
        tick_ns = entry["tick_ns"]
        cd = entry["clock_domain"]
        if not isinstance(stage, str) or not (1 <= len(stage) <= 64):
            return False
        if type(tick_ns) is not int or tick_ns < 0:
            return False
        if not isinstance(cd, str) or cd not in _ALLOWED_DEVICE_TS_CLOCK_DOMAINS:
            return False
        if "unit" in entry:
            unit_b = entry["unit"]
            if not isinstance(unit_b, str) or unit_b not in _ALLOWED_DEVICE_TS_UNITS_B:
                return False
        if "source" in entry:
            src = entry["source"]
            if not isinstance(src, str) or not (1 <= len(src) <= 128):
                return False
        return True
    return False


def _is_valid_bitstring_float_map(raw: Any, *, lo: float, hi: float) -> bool:
    if not isinstance(raw, dict):
        return False
    for k, v in raw.items():
        if not isinstance(k, str) or not _BITSTRING_RE.fullmatch(k):
            return False
        if type(v) not in (int, float) or not math.isfinite(v) or not (lo <= float(v) <= hi):
            return False
    return True


def _is_valid_pauli_float_map(raw: Any, *, lo: float, hi: float) -> bool:
    if not isinstance(raw, dict):
        return False
    for k, v in raw.items():
        if not isinstance(k, str) or not _PAULI_KEY_RE.fullmatch(k):
            return False
        if type(v) not in (int, float) or not math.isfinite(v) or not (lo <= float(v) <= hi):
            return False
    return True


def _is_valid_observable_counts(raw: Any) -> bool:
    if not isinstance(raw, dict):
        return False
    for obs, sub in raw.items():
        if not isinstance(obs, str) or not _PAULI_KEY_RE.fullmatch(obs) or not isinstance(sub, dict):
            return False
        for bits, cnt in sub.items():
            if not isinstance(bits, str) or not _BITSTRING_RE.fullmatch(bits):
                return False
            if type(cnt) is not int or cnt < 0 or cnt > _MAX_SHOTS:
                return False
    return True


def _sanitize_common_optional_fields(out: dict[str, Any]) -> None:
    if "controller_clock_domain" in out:
        ccd = out["controller_clock_domain"]
        if ccd is not None and (not isinstance(ccd, str) or ccd not in {"CONTROLLER_MONOTONIC", "NONE"}):
            out["controller_clock_domain"] = None
    if "provider_clock_domain" in out:
        pcd = out["provider_clock_domain"]
        if pcd is not None and (not isinstance(pcd, str) or pcd not in {"PROVIDER_REPORTED", "NONE"}):
            out["provider_clock_domain"] = None
    raw_dts = out.get("device_timestamps")
    if not isinstance(raw_dts, list):
        out["device_timestamps"] = []
    else:
        out["device_timestamps"] = [item for item in raw_dts if _is_valid_device_timestamp(item)]
    raw_tx = out.get("transformations")
    if not isinstance(raw_tx, list):
        out["transformations"] = []
    else:
        out["transformations"] = [item for item in raw_tx if isinstance(item, str) and len(item) <= 512]
    for ns_field in ("measured_latency_ns", "measured_jitter_ns"):
        if ns_field in out:
            val = out[ns_field]
            if val is not None and (type(val) is not int or val < 0):
                out[ns_field] = None
    for hash_field in ("controller_firmware_hash", "configuration_hash"):
        if hash_field in out:
            val = out[hash_field]
            if val is not None and (not isinstance(val, str) or len(val) > 128):
                out[hash_field] = None


def _signed_payload_fields(receipt: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "attempt_id": receipt.get("attempt_id"),
        "authority_id": receipt.get("authority_id"),
        "backend_id": receipt.get("backend_id"),
        "calibration_id": receipt.get("calibration_id"),
        "counts_sha256": receipt.get("counts_sha256"),
        "device_id": receipt.get("device_id"),
        "expires_at_utc": receipt.get("expires_at_utc"),
        "issued_at_utc": receipt.get("issued_at_utc"),
        "job_id": receipt.get("job_id"),
        "manifest_sha256": receipt.get("manifest_sha256"),
        "physical_qpu_executed": receipt.get("physical_qpu_executed"),
        "request_sha256": receipt.get("request_sha256"),
        "verification_method": receipt.get("verification_method"),
    }
    if "manifest_generation" in receipt:
        payload["manifest_generation"] = receipt["manifest_generation"]
    return payload


def create_signed_receipt_bundle(
    request_sha256: str,
    attempt_id: str,
    manifest_sha256: str,
    device_id: str,
    job_id: str,
    calibration_id: str,
    *,
    backend_id: str = "remote.qpu.emu",
    authority_id: str = "qosys-remote-provider-authority",
    counts_sha256: str | None = None,
    manifest_generation: int = 1,
    physical_qpu_executed: bool = True,
    issued_at_utc: str | None = None,
    expires_at_utc: str | None = None,
    verification_method: str = "ed25519",
    hmac_secret: str | bytes | None = None,
) -> dict[str, Any]:
    """Issue a cryptographically signed provider receipt bundle (Ed25519 default, hex-encoded)."""
    for label, val in (
        ("request_sha256", request_sha256),
        ("attempt_id", attempt_id),
        ("manifest_sha256", manifest_sha256),
        ("device_id", device_id),
        ("job_id", job_id),
        ("calibration_id", calibration_id),
        ("backend_id", backend_id),
        ("authority_id", authority_id),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ContractError(f"{label} must be a non-empty string")
    if type(manifest_generation) is not int or manifest_generation < 1 or manifest_generation > _U64_MAX:
        raise ContractError("manifest_generation must be an integer >= 1")

    method = verification_method.lower()
    if method not in {"ed25519", "hmac-sha256"}:
        raise ContractError(f"unsupported verification_method: {verification_method!r}")

    issued_dt = (
        _parse_utc_iso(issued_at_utc, "issued_at_utc")
        if issued_at_utc is not None
        else datetime.now(timezone.utc).replace(microsecond=0)
    )
    expires_dt = (
        _parse_utc_iso(expires_at_utc, "expires_at_utc")
        if expires_at_utc is not None
        else issued_dt + timedelta(days=365)
    )

    eff_counts_sha256 = (
        counts_sha256
        if counts_sha256 is not None
        else hashlib.sha256(f"{request_sha256}:{attempt_id}:{job_id}".encode("utf-8")).hexdigest()
    )

    payload: dict[str, Any] = {
        "attempt_id": attempt_id,
        "authority_id": authority_id,
        "backend_id": backend_id,
        "calibration_id": calibration_id,
        "counts_sha256": eff_counts_sha256,
        "device_id": device_id,
        "expires_at_utc": expires_dt.isoformat(),
        "issued_at_utc": issued_dt.isoformat(),
        "job_id": job_id,
        "manifest_generation": manifest_generation,
        "manifest_sha256": manifest_sha256,
        "physical_qpu_executed": bool(physical_qpu_executed),
        "request_sha256": request_sha256,
        "verification_method": method,
    }
    canonical = _canonical_json_bytes(payload)
    record_sha256 = hashlib.sha256(canonical).hexdigest()

    if method == "ed25519":
        priv_key = Ed25519PrivateKey.generate()
        pub_bytes = priv_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        public_key_hex: str | None = pub_bytes.hex()
        hmac_secret_hex: str | None = None
        signature_hex = priv_key.sign(canonical).hex()
    else:
        if hmac_secret is None:
            raise ContractError("explicit non-zero hmac_secret is required for hmac-sha256 receipt signing")
        if isinstance(hmac_secret, bytes):
            secret_bytes = hmac_secret
        elif isinstance(hmac_secret, str):
            if not hmac_secret.strip():
                raise ContractError("hmac_secret must not be empty")
            try:
                secret_bytes = bytes.fromhex(hmac_secret)
            except ValueError as exc:
                raise ContractError("hmac_secret must be bytes or hex string") from exc
        else:
            raise ContractError("hmac_secret must be bytes or hex string")
        if not secret_bytes or all(b == 0 for b in secret_bytes):
            raise ContractError("degenerate empty or all-zero hmac_secret rejected")
        public_key_hex = None
        hmac_secret_hex = secret_bytes.hex()
        signature_hex = hmac.new(secret_bytes, canonical, hashlib.sha256).hexdigest()

    receipt = dict(payload, record_sha256=record_sha256, signature=signature_hex)
    return {
        "receipt": receipt,
        "public_key": public_key_hex,
        "hmac_secret": hmac_secret_hex,
        "verification_method": method,
        "record_sha256": record_sha256,
        "authority_id": authority_id,
    }


issue_test_receipt = create_signed_receipt_bundle


def _rejected_receipt_result(reason: str) -> dict[str, Any]:
    return {
        "verified": False,
        "evidence_source": "NONE",
        "evidence_class": UNVERIFIED_CLASS,
        "physical_qpu_executed": False,
        "evidence_attestation": None,
        "reason": reason,
    }


def _is_degenerate_or_small_order_ed25519_pubkey(key_bytes: bytes) -> bool:
    if key_bytes in _DEGENERATE_ED25519_PUBKEYS:
        return True
    y = int.from_bytes(key_bytes, "little") & ((1 << 255) - 1)
    if y == 0 or y >= _ED25519_P:
        return True
    sign = key_bytes[31] >> 7
    p = _ED25519_P
    d = _ED25519_D
    y2 = (y * y) % p
    u = (y2 - 1) % p
    v = (d * y2 + 1) % p
    v3 = (v * v * v) % p
    v7 = (v3 * v3 * v) % p
    x = (u * v3 * pow((u * v7) % p, (p - 5) // 8, p)) % p
    if (v * x * x) % p != u:
        x = (x * _ED25519_SQRT_M1) % p
        if (v * x * x) % p != u:
            return True
    if x == 0 and sign:
        return True
    if (x & 1) != sign:
        x = p - x

    def _ed_add(pt1: tuple[int, int], pt2: tuple[int, int]) -> tuple[int, int]:
        x1, y1 = pt1
        x2, y2 = pt2
        dx = (d * x1 * x2 * y1 * y2) % p
        x3 = ((x1 * y2 + x2 * y1) * pow((1 + dx) % p, p - 2, p)) % p
        y3 = ((y1 * y2 + x1 * x2) * pow((1 - dx) % p, p - 2, p)) % p
        return (x3, y3)

    pt = (x, y)
    q = _ed_add(pt, pt)
    q = _ed_add(q, q)
    q = _ed_add(q, q)
    return q == (0, 1)


def verify_provider_receipt(
    receipt: dict[str, Any],
    *,
    public_key: str | None = None,
    hmac_secret: str | bytes | None = None,
    expected_verification_method: str = "ed25519",
    expected_request_sha256: str,
    expected_attempt_id: str,
    expected_manifest_sha256: str,
    expected_counts_sha256: str | None = None,
    expected_job_id: str | None = None,
    expected_device_id: str | None = None,
    expected_calibration_id: str | None = None,
    expected_backend_id: str | None = None,
    expected_manifest_generation: int | None = None,
    now_utc: str | None = None,
) -> dict[str, Any]:
    """Verify cryptographic provider receipt bound to canonical digests; deterministic across repeated calls."""
    if not isinstance(receipt, dict):
        return _rejected_receipt_result("receipt must be a dict")
    if not isinstance(expected_verification_method, str) or not expected_verification_method.strip():
        return _rejected_receipt_result("invalid expected_verification_method")

    pinned_method = expected_verification_method.lower()
    if pinned_method not in _ALLOWED_VERIFICATION_METHODS:
        return _rejected_receipt_result(f"unsupported expected_verification_method: {expected_verification_method!r}")

    for req_field in (
        "request_sha256",
        "attempt_id",
        "manifest_sha256",
        "counts_sha256",
        "device_id",
        "job_id",
        "calibration_id",
        "authority_id",
        "issued_at_utc",
        "expires_at_utc",
        "signature",
        "verification_method",
    ):
        val = receipt.get(req_field)
        if not isinstance(val, str) or not val.strip():
            return _rejected_receipt_result(f"missing or empty required receipt field: {req_field}")

    if not _is_sha256_hex(receipt.get("counts_sha256")):
        return _rejected_receipt_result("receipt counts_sha256 must be a 64-char lowercase hex SHA-256")

    rec_mgen = receipt.get("manifest_generation")
    if type(rec_mgen) is not int or rec_mgen < 1 or rec_mgen > _U64_MAX:
        return _rejected_receipt_result("receipt manifest_generation must be an integer >= 1")

    receipt_method = receipt["verification_method"].lower()
    if receipt_method != pinned_method:
        return _rejected_receipt_result(
            f"verification_method mismatch: expected {pinned_method!r}, got {receipt['verification_method']!r}"
        )

    if receipt.get("physical_qpu_executed") is not True:
        return _rejected_receipt_result("receipt physical_qpu_executed is not True")

    if receipt["request_sha256"] != expected_request_sha256:
        return _rejected_receipt_result("request_sha256 mismatch (replay or substitution)")
    if receipt["attempt_id"] != expected_attempt_id:
        return _rejected_receipt_result("attempt_id mismatch (replay or substitution)")
    if receipt["manifest_sha256"] != expected_manifest_sha256:
        return _rejected_receipt_result("manifest_sha256 mismatch")
    if expected_counts_sha256 is not None and receipt.get("counts_sha256") != expected_counts_sha256:
        return _rejected_receipt_result("counts_sha256 mismatch")
    if expected_job_id is not None and receipt.get("job_id") != expected_job_id:
        return _rejected_receipt_result("job_id mismatch")
    if expected_device_id is not None and receipt.get("device_id") != expected_device_id:
        return _rejected_receipt_result("device_id mismatch")
    if expected_calibration_id is not None and receipt.get("calibration_id") != expected_calibration_id:
        return _rejected_receipt_result("calibration_id mismatch")
    if expected_backend_id is not None and receipt.get("backend_id") != expected_backend_id:
        return _rejected_receipt_result("backend_id mismatch")
    if expected_manifest_generation is not None and rec_mgen != expected_manifest_generation:
        return _rejected_receipt_result("manifest_generation mismatch")

    try:
        issued_dt = _parse_utc_iso(receipt["issued_at_utc"], "issued_at_utc")
        expires_dt = _parse_utc_iso(receipt["expires_at_utc"], "expires_at_utc")
        now_dt = _parse_utc_iso(now_utc, "now_utc") if now_utc is not None else datetime.now(timezone.utc)
    except ContractError as exc:
        return _rejected_receipt_result(str(exc))

    if expires_dt <= issued_dt or expires_dt <= now_dt:
        return _rejected_receipt_result("provider receipt expired")
    if issued_dt > now_dt + timedelta(minutes=5):
        return _rejected_receipt_result("provider receipt issued_at_utc is in the future")

    payload = _signed_payload_fields(receipt)
    canonical = _canonical_json_bytes(payload)
    record_sha256 = hashlib.sha256(canonical).hexdigest()

    if "record_sha256" in receipt and receipt["record_sha256"] != record_sha256:
        return _rejected_receipt_result("record_sha256 mismatch with canonical payload")

    try:
        sig_bytes = bytes.fromhex(receipt["signature"])
    except ValueError:
        return _rejected_receipt_result("invalid hex encoding in signature")

    if pinned_method == "ed25519":
        if not isinstance(public_key, str) or not public_key.strip():
            return _rejected_receipt_result("missing public_key for ed25519 verification")
        try:
            key_bytes = bytes.fromhex(public_key)
        except ValueError:
            return _rejected_receipt_result("invalid hex encoding in public_key")
        if len(key_bytes) != 32 or len(sig_bytes) != 64:
            return _rejected_receipt_result("invalid Ed25519 key or signature length")
        if _is_degenerate_or_small_order_ed25519_pubkey(key_bytes):
            return _rejected_receipt_result("degenerate or small-subgroup Ed25519 public_key rejected")
        try:
            pub = Ed25519PublicKey.from_public_bytes(key_bytes)
            pub.verify(sig_bytes, canonical)
        except (InvalidSignature, ValueError):
            return _rejected_receipt_result("Ed25519 signature verification failed")
    else:
        if hmac_secret is None:
            return _rejected_receipt_result("missing hmac_secret for hmac-sha256 verification")
        if isinstance(hmac_secret, bytes):
            secret_bytes = hmac_secret
        elif isinstance(hmac_secret, str):
            if not hmac_secret.strip():
                return _rejected_receipt_result("empty hmac_secret for hmac-sha256 verification")
            try:
                secret_bytes = bytes.fromhex(hmac_secret)
            except ValueError:
                return _rejected_receipt_result("invalid hex encoding in hmac_secret")
        else:
            return _rejected_receipt_result("hmac_secret must be bytes or hex string")
        if not secret_bytes or len(sig_bytes) != 32:
            return _rejected_receipt_result("invalid HMAC-SHA256 secret or signature length")
        if all(b == 0 for b in secret_bytes):
            return _rejected_receipt_result("degenerate all-zero hmac_secret rejected")
        expected_sig = hmac.new(secret_bytes, canonical, hashlib.sha256).digest()
        if not hmac.compare_digest(sig_bytes, expected_sig):
            return _rejected_receipt_result("HMAC-SHA256 verification failed")

    return {
        "verified": True,
        "evidence_source": PROVIDER_RECEIPT_SOURCE,
        "evidence_class": PHYSICAL_QPU_CLASS,
        "physical_qpu_executed": True,
        "evidence_attestation": {
            "authority_id": receipt["authority_id"],
            "device_id": receipt["device_id"],
            "job_id": receipt["job_id"],
            "record_sha256": record_sha256,
            "verification_method": pinned_method,
            "verified_at_utc": (
                receipt["issued_at_utc"] if _is_valid_iso_datetime(receipt["issued_at_utc"]) else issued_dt.isoformat()
            ),
        },
    }


verify_receipt = verify_provider_receipt


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in "0123456789abcdef" for ch in val)


def _normalize_seed_policy(raw: Any, *, default_kind: str) -> dict[str, Any]:
    if isinstance(raw, dict):
        kind = raw.get("kind")
        if isinstance(kind, str) and kind in _SEED_POLICY_KINDS:
            seed_val = raw.get("seed")
            if seed_val is None or (type(seed_val) is int and 0 <= seed_val <= (1 << 64) - 1):
                return {"kind": kind, "seed": seed_val}
            return {"kind": kind, "seed": None}
    return {"kind": default_kind, "seed": None}


def enforce_receipt_policy(
    untrusted_report: dict[str, Any],
    *,
    public_key: str | None = None,
    hmac_secret: str | bytes | None = None,
    expected_verification_method: str = "ed25519",
    expected_request_sha256: str | None = None,
    expected_attempt_id: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_qubits: int | None = None,
    now_utc: str | None = None,
) -> dict[str, Any]:
    """Fail-closed policy gate: reject/downgrade unattested physical QPU claims with v1 schema parity."""
    if not isinstance(untrusted_report, dict):
        raise ContractError("untrusted_report must be a dict")

    receipt = untrusted_report.get("receipt") if "receipt" in untrusted_report else untrusted_report.get("provider_receipt")
    report_req_sha = untrusted_report.get("request_sha256")
    report_att_id = untrusted_report.get("attempt_id")
    report_man_sha = untrusted_report.get("manifest_sha256")

    req_sha = expected_request_sha256 if expected_request_sha256 is not None else (report_req_sha if isinstance(report_req_sha, str) else "")
    att_id = expected_attempt_id if expected_attempt_id is not None else (report_att_id if isinstance(report_att_id, str) else "")
    man_sha = expected_manifest_sha256 if expected_manifest_sha256 is not None else (report_man_sha if isinstance(report_man_sha, str) else "")

    mismatch_reason: str | None = None
    if expected_request_sha256 is not None and report_req_sha is not None and report_req_sha != expected_request_sha256:
        mismatch_reason = "untrusted_report request_sha256 mismatches expected_request_sha256"
    elif expected_attempt_id is not None and report_att_id is not None and report_att_id != expected_attempt_id:
        mismatch_reason = "untrusted_report attempt_id mismatches expected_attempt_id"
    elif expected_manifest_sha256 is not None and report_man_sha is not None and report_man_sha != expected_manifest_sha256:
        mismatch_reason = "untrusted_report manifest_sha256 mismatches expected_manifest_sha256"
    elif untrusted_report.get("status") not in (None, "COMPLETED"):
        mismatch_reason = f"untrusted_report status {untrusted_report.get('status')!r} cannot be promoted to PHYSICAL_QPU"

    eff_qubits: int | None = expected_qubits
    if mismatch_reason is None and eff_qubits is None and "qubits" in untrusted_report and untrusted_report["qubits"] is not None:
        raw_q = untrusted_report["qubits"]
        if type(raw_q) is not int or not (1 <= raw_q <= 12):
            mismatch_reason = "untrusted_report qubits must be an integer in 1..12"
        else:
            eff_qubits = raw_q
    if mismatch_reason is None and expected_qubits is not None and (type(expected_qubits) is not int or not (1 <= expected_qubits <= 12)):
        mismatch_reason = "expected_qubits must be an integer in 1..12"

    exp_counts_sha256: str | None = None
    if mismatch_reason is None:
        raw_counts = untrusted_report.get("counts")
        raw_shots = untrusted_report.get("shots")
        if (
            not isinstance(raw_counts, dict)
            or len(raw_counts) == 0
            or any(
                not isinstance(k, str)
                or not _BITSTRING_RE.fullmatch(k)
                or type(v) is not int
                or v <= 0
                or v > _MAX_SHOTS
                for k, v in raw_counts.items()
            )
        ):
            mismatch_reason = (
                "untrusted_report counts must be a non-empty dict of valid bitstrings (1..12 bits) and positive integer counts"
            )
        elif len({len(k) for k in raw_counts}) != 1:
            mismatch_reason = "untrusted_report counts contain mixed-length bitstrings"
        elif eff_qubits is not None and len(next(iter(raw_counts))) != eff_qubits:
            mismatch_reason = f"untrusted_report bitstring length mismatches expected qubits ({eff_qubits})"
        elif sum(raw_counts.values()) < 1:
            mismatch_reason = "untrusted_report counts must sum to at least 1"
        elif (
            type(raw_shots) is not int
            or raw_shots < 1
            or raw_shots > _MAX_SHOTS
            or sum(raw_counts.values()) != raw_shots
        ):
            mismatch_reason = "untrusted_report counts do not conserve reported shots (shots >= 1 required)"
        else:
            exp_counts_sha256 = _canonical_sha256(raw_counts)

    exp_job_id: str | None = None
    if mismatch_reason is None:
        raw_prov_job = untrusted_report.get("provider_job_id")
        raw_job = untrusted_report.get("job_id")
        if raw_prov_job is not None and raw_job is not None and raw_prov_job != raw_job:
            mismatch_reason = "untrusted_report provider_job_id conflicts with job_id"
        elif raw_prov_job is not None:
            if not isinstance(raw_prov_job, str) or not raw_prov_job.strip():
                mismatch_reason = "untrusted_report provider_job_id must be a non-empty string"
            else:
                exp_job_id = raw_prov_job
        elif raw_job is not None:
            if not isinstance(raw_job, str) or not raw_job.strip():
                mismatch_reason = "untrusted_report job_id must be a non-empty string"
            else:
                exp_job_id = raw_job

    exp_device_id: str | None = None
    if mismatch_reason is None and "device_id" in untrusted_report and untrusted_report["device_id"] is not None:
        raw_dev = untrusted_report["device_id"]
        if not isinstance(raw_dev, str) or not raw_dev.strip():
            mismatch_reason = "untrusted_report device_id must be a non-empty string"
        else:
            exp_device_id = raw_dev

    exp_cal_id: str | None = None
    if mismatch_reason is None and "calibration_id" in untrusted_report and untrusted_report["calibration_id"] is not None:
        raw_cal = untrusted_report["calibration_id"]
        if not isinstance(raw_cal, str) or not raw_cal.strip():
            mismatch_reason = "untrusted_report calibration_id must be a non-empty string"
        else:
            exp_cal_id = raw_cal

    exp_backend_id: str | None = None
    if mismatch_reason is None and "backend_id" in untrusted_report:
        raw_bid = untrusted_report["backend_id"]
        if not isinstance(raw_bid, str) or not raw_bid.strip() or len(raw_bid) > 128:
            mismatch_reason = "untrusted_report backend_id must be a non-empty string (<= 128 chars)"
        else:
            exp_backend_id = raw_bid

    exp_manifest_generation: int | None = None
    if mismatch_reason is None and "manifest_generation" in untrusted_report:
        raw_mgen = untrusted_report["manifest_generation"]
        if type(raw_mgen) is not int or raw_mgen < 1 or raw_mgen > _U64_MAX:
            mismatch_reason = "untrusted_report manifest_generation must be an integer >= 1"
        else:
            exp_manifest_generation = raw_mgen

    if mismatch_reason is None and (not isinstance(att_id, str) or not att_id.strip() or len(att_id) > 128):
        mismatch_reason = "attempt_id must be a non-empty string (<= 128 chars)"

    rejection_reason = mismatch_reason or "Untrusted physical_qpu claim rejected without valid cryptographic provider receipt"

    if (
        mismatch_reason is None
        and isinstance(receipt, dict)
        and req_sha
        and att_id
        and man_sha
        and exp_counts_sha256 is not None
    ):
        verified = verify_provider_receipt(
            receipt,
            public_key=public_key,
            hmac_secret=hmac_secret,
            expected_verification_method=expected_verification_method,
            expected_request_sha256=req_sha,
            expected_attempt_id=att_id,
            expected_manifest_sha256=man_sha,
            expected_counts_sha256=exp_counts_sha256,
            expected_job_id=exp_job_id,
            expected_device_id=exp_device_id,
            expected_calibration_id=exp_cal_id,
            expected_backend_id=exp_backend_id,
            expected_manifest_generation=exp_manifest_generation,
            now_utc=now_utc,
        )
        r_bid = receipt.get("backend_id")
        r_mgen = receipt.get("manifest_generation")
        receipt_fields_valid = (
            isinstance(r_bid, str)
            and bool(r_bid.strip())
            and len(r_bid) <= 128
            and type(r_mgen) is int
            and 1 <= r_mgen <= _U64_MAX
            and isinstance(receipt.get("job_id"), str)
            and 1 <= len(receipt["job_id"]) <= 256
            and isinstance(receipt.get("calibration_id"), str)
            and 1 <= len(receipt["calibration_id"]) <= 256
            and isinstance(receipt.get("device_id"), str)
            and 1 <= len(receipt["device_id"]) <= 256
            and isinstance(receipt.get("authority_id"), str)
            and 1 <= len(receipt["authority_id"]) <= 256
        )
        if verified["verified"] and receipt_fields_valid:
            out = {k: v for k, v in untrusted_report.items() if isinstance(k, str) and k in _ALLOWED_RESULT_V1_KEYS}
            out["result_version"] = RESULT_VERSION
            req_id = out.get("request_id")
            out["request_id"] = req_id if isinstance(req_id, str) and 1 <= len(req_id) <= 128 else f"req-{att_id[:120]}"
            out["attempt_id"] = att_id
            out["status"] = "COMPLETED"
            out["request_sha256"] = req_sha if _is_sha256_hex(req_sha) else ("0" * 64)
            out["backend_id"] = r_bid
            bver = out.get("backend_version")
            out["backend_version"] = bver if isinstance(bver, str) and 1 <= len(bver) <= 64 else "1.0.0"
            out["manifest_generation"] = r_mgen
            out["reported_evidence_class"] = PHYSICAL_QPU_CLASS
            out["evidence_class"] = PHYSICAL_QPU_CLASS
            out["evidence_source"] = PROVIDER_RECEIPT_SOURCE
            out["physical_qpu_executed"] = True
            out["provider_job_id"] = receipt["job_id"]
            out["calibration_id"] = receipt["calibration_id"]
            out["noise_model_id"] = None
            out["evidence_attestation"] = verified["evidence_attestation"]

            out["counts"] = dict(untrusted_report["counts"])
            out["shots"] = sum(out["counts"].values())
            out["seed_policy"] = _normalize_seed_policy(out.get("seed_policy"), default_kind="PROVIDER_DEFINED")
            default_ts = verified["evidence_attestation"]["verified_at_utc"]
            if not _is_valid_iso_datetime(out.get("started_at_utc")):
                out["started_at_utc"] = default_ts
            if not _is_valid_iso_datetime(out.get("finished_at_utc")):
                out["finished_at_utc"] = default_ts
            if type(out.get("service_duration_ns")) is not int or out["service_duration_ns"] < 0:
                out["service_duration_ns"] = 1
            scd = out.get("service_clock_domain")
            if not isinstance(scd, str) or scd not in {"HOST_MONOTONIC", "NONE"}:
                out["service_clock_domain"] = SERVICE_CLOCK_DOMAIN
            _sanitize_common_optional_fields(out)
            if "exact_probabilities" in out and not _is_valid_bitstring_float_map(out["exact_probabilities"], lo=0.0, hi=1.0):
                out.pop("exact_probabilities", None)
            if "expectation_values" in out and not _is_valid_pauli_float_map(out["expectation_values"], lo=-1.0, hi=1.0):
                out.pop("expectation_values", None)
            if "exact_expectation_values" in out and not _is_valid_pauli_float_map(
                out["exact_expectation_values"], lo=-1.0, hi=1.0
            ):
                out.pop("exact_expectation_values", None)
            if "expectation_sem" in out and not _is_valid_pauli_float_map(out["expectation_sem"], lo=0.0, hi=1.0):
                out.pop("expectation_sem", None)
            if "observable_counts" in out and not _is_valid_observable_counts(out["observable_counts"]):
                out.pop("observable_counts", None)
            err = out.get("error")
            if err is not None:
                if (
                    not isinstance(err, dict)
                    or set(err.keys()) != {"code", "message"}
                    or not isinstance(err.get("code"), str)
                    or not (1 <= len(err["code"]) <= 64)
                    or not isinstance(err.get("message"), str)
                    or len(err["message"]) > 1024
                ):
                    out["error"] = None
            elif "error" not in out:
                out["error"] = None
            return out
        if verified["verified"] and not receipt_fields_valid:
            rejection_reason = "receipt missing or invalid backend_id, manifest_generation, job_id, device_id, or calibration_id"
        else:
            rejection_reason = verified.get("reason", rejection_reason)

    downgraded = {k: v for k, v in untrusted_report.items() if isinstance(k, str) and k in _ALLOWED_RESULT_V1_KEYS}
    for opt_k in (
        "exact_probabilities",
        "expectation_values",
        "observable_counts",
        "exact_expectation_values",
        "expectation_sem",
    ):
        downgraded.pop(opt_k, None)

    downgraded["result_version"] = RESULT_VERSION
    req_id = downgraded.get("request_id")
    downgraded["request_id"] = req_id if isinstance(req_id, str) and 1 <= len(req_id) <= 128 else "untrusted-request"
    downgraded["attempt_id"] = att_id if isinstance(att_id, str) and 1 <= len(att_id) <= 128 else "untrusted-attempt"
    downgraded["status"] = "REJECTED"
    downgraded["request_sha256"] = req_sha if _is_sha256_hex(req_sha) else ("0" * 64)
    bid = downgraded.get("backend_id")
    downgraded["backend_id"] = bid if isinstance(bid, str) and 1 <= len(bid) <= 128 else "remote.qpu"
    bver = downgraded.get("backend_version")
    downgraded["backend_version"] = bver if isinstance(bver, str) and 1 <= len(bver) <= 64 else "0.0.0"
    mgen = downgraded.get("manifest_generation")
    downgraded["manifest_generation"] = mgen if type(mgen) is int and 0 <= mgen <= _U64_MAX else 0
    rep_cls = downgraded.get("reported_evidence_class")
    if not isinstance(rep_cls, str) or rep_cls not in _REPORTED_EVIDENCE_CLASSES:
        rep_cls = PHYSICAL_QPU_CLASS if untrusted_report.get("reported_physical_qpu") is True else REMOTE_EMULATION_CLASS
    downgraded["reported_evidence_class"] = rep_cls
    downgraded["evidence_class"] = UNVERIFIED_CLASS
    downgraded["evidence_source"] = "NONE"
    downgraded["physical_qpu_executed"] = False
    downgraded["provider_job_id"] = None
    downgraded["shots"] = 0
    downgraded["counts"] = {}
    downgraded["seed_policy"] = _normalize_seed_policy(downgraded.get("seed_policy"), default_kind="NOT_APPLICABLE")
    if not _is_valid_iso_datetime(downgraded.get("started_at_utc")):
        downgraded["started_at_utc"] = None
    if not _is_valid_iso_datetime(downgraded.get("finished_at_utc")):
        downgraded["finished_at_utc"] = None
    if type(downgraded.get("service_duration_ns")) is not int or downgraded["service_duration_ns"] < 0:
        downgraded["service_duration_ns"] = 0
    scd_down = downgraded.get("service_clock_domain")
    if not isinstance(scd_down, str) or scd_down not in {"HOST_MONOTONIC", "NONE"}:
        downgraded["service_clock_domain"] = SERVICE_CLOCK_DOMAIN
    _sanitize_common_optional_fields(downgraded)
    cal = downgraded.get("calibration_id")
    if not isinstance(cal, str) or len(cal) > 256:
        downgraded["calibration_id"] = None
    downgraded["noise_model_id"] = None
    downgraded["evidence_attestation"] = None
    downgraded["error"] = {
        "code": "UNVERIFIED_PHYSICAL_CLAIM",
        "message": str(rejection_reason)[:1024],
    }
    return downgraded


class RemoteProviderAdapter:
    """G9a Remote Provider Adapter (REMOTE_PROTOCOL_EMULATION)."""

    backend_id = "remote.emu"
    backend_version = "0.2.0-emu"
    manifest_generation = 1
    calibration_id = "cal-remote-emu-2026-12-02"

    def __init__(self, *, backend_id: str = "remote.emu") -> None:
        self.backend_id = backend_id
        self._jobs: dict[str, dict[str, Any]] = {}
        self._attempt_to_job: dict[str, str] = {}

    def manifest(self) -> dict[str, Any]:
        return {
            "abi": "qosys.qhal.v1",
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "claimed_evidence_class": REMOTE_EMULATION_CLASS,
            "claimed_physical_qpu": False,
            "manifest_generation": self.manifest_generation,
            "max_qubits": 12,
            "operations": ["H", "X", "CX", "CZ", "SWAP", "RX", "RY", "RZ", "MEASURE_ALL"],
            "mid_circuit_measurement": False,
            "noise_model": "none",
            "clock_domain": PROVIDER_CLOCK_DOMAIN,
            "calibration_id": self.calibration_id,
            "calibration_valid_until": "2027-12-31T23:59:59+00:00",
            "observables_supported": True,
        }

    def _allocate_job_id(self, request_sha256: str, attempt_id: str) -> str:
        if attempt_id in self._attempt_to_job:
            return self._attempt_to_job[attempt_id]
        digest = hashlib.sha256(f"{self.backend_id}:{request_sha256}:{attempt_id}".encode("utf-8")).hexdigest()[:16]
        job_id = f"remote-job-{digest}"
        self._attempt_to_job[attempt_id] = job_id
        return job_id

    def _resolve_attempt_id(self, request: ExecutionRequestV1, attempt_id: Any) -> str:
        if attempt_id is _UNSET:
            return f"{request.request_id[:112]}-remote-attempt-1"
        return _validate_trimmed_id(attempt_id, "attempt_id")

    def submit(self, req: dict[str, Any], *, attempt_id: str = _UNSET) -> dict[str, Any]:
        request = ExecutionRequestV1.from_dict(req, allow_physical_qpu=False)
        request_sha256 = _canonical_sha256(req)
        eff_attempt = self._resolve_attempt_id(request, attempt_id)

        if eff_attempt in self._attempt_to_job:
            existing_job_id = self._attempt_to_job[eff_attempt]
            existing = self._jobs[existing_job_id]
            if existing["request_sha256"] != request_sha256:
                raise ContractError(f"attempt_id {eff_attempt!r} is already bound to a different request_sha256")
            return {
                "provider_job_id": existing_job_id,
                "attempt_id": eff_attempt,
                "status": existing["status"],
                "physical_qpu_executed": False,
            }

        job_id = self._allocate_job_id(request_sha256, eff_attempt)
        self._jobs[job_id] = {
            "provider_job_id": job_id,
            "attempt_id": eff_attempt,
            "request": dict(req),
            "request_sha256": request_sha256,
            "status": "PENDING",
            "poll_count": 0,
            "result": None,
        }
        return {
            "provider_job_id": job_id,
            "attempt_id": eff_attempt,
            "status": "PENDING",
            "physical_qpu_executed": False,
        }

    def poll(self, job_id: str) -> dict[str, Any]:
        if not isinstance(job_id, str):
            raise ContractError(f"unknown provider_job_id: {job_id!r}")
        job = self._jobs.get(job_id)
        if job is None:
            raise ContractError(f"unknown provider_job_id: {job_id!r}")

        status = job["status"]
        if status in TERMINAL_STATUSES:
            if job.get("result") is not None:
                return dict(job["result"])
            return {
                "provider_job_id": job_id,
                "attempt_id": job["attempt_id"],
                "status": status,
                "counts": {},
                "shots": 0,
                "physical_qpu_executed": False,
            }

        if job["poll_count"] == 0:
            job["poll_count"] += 1
            return {
                "provider_job_id": job_id,
                "attempt_id": job["attempt_id"],
                "status": "PENDING",
                "physical_qpu_executed": False,
            }

        result = self.execute(job["request"], attempt_id=job["attempt_id"], _job_id=job_id)
        job["status"] = result["status"]
        job["result"] = result
        return dict(result)

    def cancel(self, job_id: str) -> dict[str, Any]:
        if not isinstance(job_id, str):
            raise ContractError(f"unknown provider_job_id: {job_id!r}")
        job = self._jobs.get(job_id)
        if job is None:
            raise ContractError(f"unknown provider_job_id: {job_id!r}")
        if job["status"] in TERMINAL_STATUSES:
            return {
                "provider_job_id": job_id,
                "attempt_id": job["attempt_id"],
                "status": "ALREADY_TERMINAL",
                "terminal_status": job["status"],
                "physical_qpu_executed": False,
            }
        job["status"] = "CANCELLED"
        return {
            "provider_job_id": job_id,
            "attempt_id": job["attempt_id"],
            "status": "CANCELLED",
            "physical_qpu_executed": False,
        }

    def execute(
        self,
        req: dict[str, Any],
        *,
        attempt_id: str = _UNSET,
        simulate_transport_drop: bool = False,
        transport_drop: bool = False,
        _job_id: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        request = ExecutionRequestV1.from_dict(req, allow_physical_qpu=False)
        request_sha256 = _canonical_sha256(req)
        eff_attempt = self._resolve_attempt_id(request, attempt_id)

        existing_job_id = _job_id or self._attempt_to_job.get(eff_attempt)
        if existing_job_id is not None and existing_job_id in self._jobs:
            existing_job = self._jobs[existing_job_id]
            if existing_job["status"] in TERMINAL_STATUSES:
                raise ContractError(
                    f"attempt_id {eff_attempt!r} is already in terminal status {existing_job['status']!r}; refusing overwrite"
                )
            if existing_job["request_sha256"] != request_sha256:
                raise ContractError(f"attempt_id {eff_attempt!r} is already bound to a different request_sha256")

        job_id = _job_id or self._allocate_job_id(request_sha256, eff_attempt)
        now_iso = datetime.now(timezone.utc).isoformat()

        if simulate_transport_drop or transport_drop:
            unknown_res: dict[str, Any] = {
                "result_version": RESULT_VERSION,
                "request_id": request.request_id,
                "attempt_id": eff_attempt,
                "status": "OUTCOME_UNKNOWN",
                "request_sha256": request_sha256,
                "backend_id": self.backend_id,
                "backend_version": self.backend_version,
                "manifest_generation": self.manifest_generation,
                "reported_evidence_class": REMOTE_EMULATION_CLASS,
                "evidence_class": REMOTE_EMULATION_CLASS,
                "evidence_source": REMOTE_EMULATION_SOURCE,
                "physical_qpu_executed": False,
                "provider_job_id": job_id,
                "shots": 0,
                "counts": {},
                "seed_policy": {"kind": "SEEDED_PRNG", "seed": request.seed},
                "started_at_utc": now_iso,
                "finished_at_utc": now_iso,
                "service_duration_ns": 1,
                "service_clock_domain": SERVICE_CLOCK_DOMAIN,
                "provider_clock_domain": PROVIDER_CLOCK_DOMAIN,
                "device_timestamps": [
                    {
                        "stage": "provider_submit",
                        "clock_domain": PROVIDER_CLOCK_DOMAIN,
                        "tick_ns": 1000,
                        "unit": "ns",
                        "source": self.backend_id,
                    }
                ],
                "transformations": list(request.transformations),
                "calibration_id": self.calibration_id,
                "noise_model_id": None,
                "evidence_attestation": None,
                "error": {
                    "code": "OUTCOME_UNKNOWN",
                    "message": "Transport dropped after submit; refusing silent resubmission or count fabrication",
                },
            }
            self._jobs[job_id] = {
                "provider_job_id": job_id,
                "attempt_id": eff_attempt,
                "request": dict(req),
                "request_sha256": request_sha256,
                "status": "OUTCOME_UNKNOWN",
                "poll_count": 1,
                "result": unknown_res,
            }
            return unknown_res

        delegated_req = dict(req, backend="vqpu.local")
        sim_res = execute_v1(delegated_req)
        result: dict[str, Any] = {
            "result_version": RESULT_VERSION,
            "request_id": request.request_id,
            "attempt_id": eff_attempt,
            "status": "COMPLETED",
            "request_sha256": request_sha256,
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "manifest_generation": self.manifest_generation,
            "reported_evidence_class": REMOTE_EMULATION_CLASS,
            "evidence_class": REMOTE_EMULATION_CLASS,
            "evidence_source": REMOTE_EMULATION_SOURCE,
            "physical_qpu_executed": False,
            "provider_job_id": job_id,
            "shots": sim_res["shots"],
            "counts": sim_res["counts"],
            "seed_policy": sim_res["seed_policy"],
            "started_at_utc": sim_res["started_at_utc"],
            "finished_at_utc": sim_res["finished_at_utc"],
            "service_duration_ns": max(1, int(sim_res["service_duration_ns"])),
            "service_clock_domain": SERVICE_CLOCK_DOMAIN,
            "provider_clock_domain": PROVIDER_CLOCK_DOMAIN,
            "device_timestamps": [
                {
                    "stage": "provider_submit",
                    "clock_domain": PROVIDER_CLOCK_DOMAIN,
                    "tick_ns": 1_000,
                    "unit": "ns",
                    "source": self.backend_id,
                },
                {
                    "stage": "provider_complete",
                    "clock_domain": PROVIDER_CLOCK_DOMAIN,
                    "tick_ns": 51_000,
                    "unit": "ns",
                    "source": self.backend_id,
                },
            ],
            "transformations": list(sim_res["transformations"]),
            "calibration_id": self.calibration_id,
            "noise_model_id": None,
            "evidence_attestation": None,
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

        self._jobs[job_id] = {
            "provider_job_id": job_id,
            "attempt_id": eff_attempt,
            "request": dict(req),
            "request_sha256": request_sha256,
            "status": "COMPLETED",
            "poll_count": 1,
            "result": result,
        }
        return result

    def enforce_receipt_policy(
        self,
        untrusted_report: dict[str, Any],
        *,
        public_key: str | None = None,
        hmac_secret: str | bytes | None = None,
        expected_verification_method: str = "ed25519",
        expected_request_sha256: str | None = None,
        expected_attempt_id: str | None = None,
        expected_manifest_sha256: str | None = None,
        expected_qubits: int | None = None,
        now_utc: str | None = None,
    ) -> dict[str, Any]:
        return enforce_receipt_policy(
            untrusted_report,
            public_key=public_key,
            hmac_secret=hmac_secret,
            expected_verification_method=expected_verification_method,
            expected_request_sha256=expected_request_sha256,
            expected_attempt_id=expected_attempt_id,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_qubits=expected_qubits,
            now_utc=now_utc,
        )


G9aRemoteDriver = RemoteProviderAdapter

__all__ = [
    "PHYSICAL_QPU_CLASS",
    "PROVIDER_CLOCK_DOMAIN",
    "PROVIDER_RECEIPT_SOURCE",
    "REMOTE_EMULATION_CLASS",
    "REMOTE_EMULATION_SOURCE",
    "RemoteProviderAdapter",
    "G9aRemoteDriver",
    "UNVERIFIED_CLASS",
    "create_signed_receipt_bundle",
    "enforce_receipt_policy",
    "issue_test_receipt",
    "verify_provider_receipt",
    "verify_receipt",
]
