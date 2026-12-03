"""SHA-256 verified loader for real QPU hardware calibration snapshots (Emerald 54q, Cepheus 108q, Forte 36q).

Loads oq-cal.device_calibration v0.1 JSON snapshots from `evidence/g9b/calibrations/`,
verifies file integrity via pinned SHA-256 digests, validates physical bounds
(T1 > 0, 0 < T2 <= 2*T1, row-stochastic readout confusion matrices, edge endpoints),
and derives empirical simultaneous-driving crosstalk and spatial heterogeneity parameters
directly from measured hardware telemetry (Rigetti Cepheus-1-108Q `rb` vs `simultaneous_rb`,
IQM Emerald readout confusion matrices and CZ interleaved RB).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .contract import REPO_ROOT


CALIBRATIONS_DIR = REPO_ROOT / "evidence" / "g9b" / "calibrations"

# Pinned SHA-256 digests of the live hardware calibration snapshots downloaded 2026-12-02.
PINNED_CALIBRATION_SHA256: dict[str, str] = {
    "Emerald-calibration.json": "f0b551167efeb25527b656c95f95c02a11bc386f2a748ab9d45fb0445b999d75",
    "Cepheus-1-108Q-calibration.json": "17de4f52b8ef6bf10bc8e177c8b80078cc39fc8153ac4b2ba59bfd4c0770822d",
    "Forte-Enterprise-calibration.json": "30fb648f8b33c1a252d8267dc5e7bb4f06357b182ae6e86edbe779b9616bffec",
}

DEVICE_FILE_MAP: dict[str, str] = {
    "emerald": "Emerald-calibration.json",
    "emerald_54q": "Emerald-calibration.json",
    "cepheus": "Cepheus-1-108Q-calibration.json",
    "cepheus_108q": "Cepheus-1-108Q-calibration.json",
    "forte": "Forte-Enterprise-calibration.json",
    "forte_enterprise": "Forte-Enterprise-calibration.json",
}

# Standard superconducting transmon pulse durations (us) used when oq-cal snapshots
# do not publish per-gate durations (Emerald and Cepheus omit pulse duration fields;
# IonQ Forte Enterprise publishes explicit 63 us / 650 us gate durations in JSON).
SUPERCONDUCTING_DEFAULT_GATE_TIMES_US: dict[str, dict[str, float]] = {
    "aws:iqm:qpu:emerald": {"1q": 0.040, "2q_cz": 0.120},
    "aws:rigetti:qpu:cepheus-1-108q": {"1q": 0.040, "2q_cz": 0.180},
}


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class EmpiricalCrosstalkModel:
    """Empirical simultaneous-driving crosstalk statistics derived strictly from Cepheus-1-108Q."""

    source_device_id: str
    source_sha256: str
    n_total_paired_qubits: int
    n_operational_qubits: int
    median_error_multiplier: float
    p75_error_multiplier: float
    iqr_error_multiplier: float
    all_qubits_median_multiplier: float
    all_qubits_p75_multiplier: float
    median_delta_1q_error: float
    p75_delta_1q_error: float
    median_per_neighbor_1q_error: float
    p75_per_neighbor_1q_error: float


@dataclass(frozen=True)
class EmpiricalDriftProfile:
    """Empirical spatial parameter spread of a real chip used to bound R2/R4 drift realistically."""

    t1_us_min: float
    t1_us_p10: float
    t1_us_median: float
    t1_us_max: float
    t1_us_iqr: float
    t2_us_min: float
    t2_us_p10: float
    t2_us_median: float
    t2_us_max: float
    t2_us_iqr: float
    p1q_min: float
    p1q_median: float
    p1q_p90: float
    p1q_max: float
    p2q_min: float
    p2q_median: float
    p2q_p75: float
    p2q_p90: float
    p2q_p95: float
    p2q_max: float
    readout_err_min: float
    readout_err_median: float
    readout_err_p90: float
    readout_err_max: float


@dataclass(frozen=True)
class HardwareCalibrationProfile:
    """Validated per-qubit / per-edge calibration profile for a real superconducting QPU."""

    key: str
    device_id: str
    vendor: str
    model: str
    captured_at: str
    source_file: str
    sha256: str
    declared_num_qubits: int
    active_qubits: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    adjacency: dict[int, tuple[int, ...]]
    t1_us: dict[int, float]
    t2_us: dict[int, float]
    p1q_isolated: dict[int, float]
    p1q_simultaneous: dict[int, float]
    p2q_cz: dict[tuple[int, int], float]
    readout_err: dict[int, float]
    # Row-stochastic 2x2 matrix [[P(meas=0|true=0), P(meas=1|true=0)], [P(meas=0|true=1), P(meas=1|true=1)]]
    readout_confusion: dict[int, tuple[tuple[float, float], tuple[float, float]]]
    readout_confusion_native: bool
    has_isolated_rb: bool
    has_simultaneous_rb: bool
    gate_time_1q_us: float
    gate_time_2q_us: float
    crosstalk_model: EmpiricalCrosstalkModel
    drift_profile: EmpiricalDriftProfile


@dataclass(frozen=True)
class AggregateHardwareProfile:
    """Validated aggregate hardware calibration profile (e.g., IonQ Forte Enterprise 36q)."""

    key: str
    device_id: str
    vendor: str
    model: str
    captured_at: str
    source_file: str
    sha256: str
    num_qubits: int
    t1_s: float
    t2_s: float
    readout_fidelity: float
    readout_duration_us: float
    gate_1q_fidelity: float
    gate_1q_duration_us: float
    gate_2q_fidelity: float
    gate_2q_duration_us: float
    reset_duration_us: float


def _parse_qubit_index(label: str) -> int:
    if not isinstance(label, str) or not label.startswith("$"):
        raise ValueError(f"Expected oq-cal qubit label '$<int>', got {label!r}")
    return int(label[1:])


def _verify_and_read_json(filename: str, calibrations_dir: Path, verify_sha256: bool) -> tuple[dict[str, Any], str, Path]:
    path = calibrations_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing hardware calibration snapshot: {path}")
    actual_sha = compute_file_sha256(path)
    if verify_sha256:
        expected_sha = PINNED_CALIBRATION_SHA256.get(filename)
        if expected_sha is None:
            raise ValueError(f"No pinned SHA-256 digest registered for {filename!r}")
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("oq-cal", {}).get("name") != "oq-cal.device_calibration":
        raise ValueError(f"Unexpected oq-cal schema in {filename}: {payload.get('oq-cal')!r}")
    return payload, actual_sha, path


def _emerald_readout_asymmetry_ratio(calibrations_dir: Path, verify_sha256: bool) -> float:
    """Extract median P(1|0)/P(0|1) readout asymmetry directly from Emerald's 54 confusion matrices."""
    payload, _, _ = _verify_and_read_json("Emerald-calibration.json", calibrations_dir, verify_sha256)
    ratios: list[float] = []
    for qdata in payload["qubits"].values():
        cm = qdata["readout"]["confusion_matrix"]
        p01 = float(cm[0][1])
        p10 = float(cm[1][0])
        if p10 > 1e-9:
            ratios.append(p01 / p10)
    if not ratios:
        raise ValueError("Emerald calibration lacks valid readout confusion matrices")
    return float(np.median(ratios))


def _row_stochastic_confusion_from_fidelity(readout_fidelity: float, asymmetry_ratio: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Construct exact row-stochastic 2x2 confusion matrix preserving 0.5*(p00+p11) == readout_fidelity."""
    f = max(0.0, min(1.0, float(readout_fidelity)))
    err = 1.0 - f
    r = max(0.0, float(asymmetry_ratio))
    p10 = min(1.0, (2.0 * err) / (1.0 + r))
    p01 = max(0.0, min(1.0, 2.0 * err - p10))
    return ((1.0 - p01, p01), (p10, 1.0 - p10))


@lru_cache(maxsize=4)
def extract_cepheus_crosstalk_model(
    calibrations_dir: Path = CALIBRATIONS_DIR,
    verify_sha256: bool = True,
) -> EmpiricalCrosstalkModel:
    """Compute exact simultaneous-vs-isolated 1Q RB crosstalk statistics from Cepheus-1-108Q."""
    payload, actual_sha, _ = _verify_and_read_json(
        "Cepheus-1-108Q-calibration.json", Path(calibrations_dir), verify_sha256
    )
    qubits = payload["qubits"]
    q_ids = {_parse_qubit_index(k) for k in qubits}
    deg: dict[int, int] = {q: 0 for q in q_ids}
    seen_edges: set[tuple[int, int]] = set()
    for g in payload["gates"]:
        if g.get("name") == "cz":
            u, v = _parse_qubit_index(g["qubits"][0]), _parse_qubit_index(g["qubits"][1])
            edge = (min(u, v), max(u, v))
            if u in deg and v in deg and edge not in seen_edges:
                seen_edges.add(edge)
                deg[u] += 1
                deg[v] += 1

    ratios_all: list[float] = []
    ratios_op: list[float] = []
    deltas_op: list[float] = []
    per_nbr_op: list[float] = []

    for qkey, qdata in qubits.items():
        qid = _parse_qubit_index(qkey)
        bmap = {
            b["protocol"]: float(b["fidelity"]["value"])
            for b in qdata.get("benchmarks", [])
            if "fidelity" in b and b["fidelity"].get("value") is not None
        }
        if "rb" in bmap and "simultaneous_rb" in bmap:
            f_iso = bmap["rb"]
            f_sim = bmap["simultaneous_rb"]
            e_iso = max(1e-9, 1.0 - f_iso)
            e_sim = max(1e-9, 1.0 - f_sim)
            ratio = e_sim / e_iso
            ratios_all.append(ratio)
            if f_iso > 0.90 and f_sim > 0.90:
                ratios_op.append(ratio)
                delta = e_sim - e_iso
                deltas_op.append(delta)
                per_nbr_op.append(max(0.0, delta) / max(1, deg[qid]))

    if len(ratios_op) < 50:
        raise ValueError(f"Expected >= 50 operational paired RB/simultaneous_rb qubits, got {len(ratios_op)}")

    q75, q25 = np.percentile(ratios_op, [75.0, 25.0])
    return EmpiricalCrosstalkModel(
        source_device_id=str(payload["device"]["id"]),
        source_sha256=actual_sha,
        n_total_paired_qubits=len(ratios_all),
        n_operational_qubits=len(ratios_op),
        median_error_multiplier=float(np.median(ratios_op)),
        p75_error_multiplier=float(q75),
        iqr_error_multiplier=float(q75 - q25),
        all_qubits_median_multiplier=float(np.median(ratios_all)),
        all_qubits_p75_multiplier=float(np.percentile(ratios_all, 75.0)),
        median_delta_1q_error=float(np.median(deltas_op)),
        p75_delta_1q_error=float(np.percentile(deltas_op, 75.0)),
        median_per_neighbor_1q_error=float(np.median(per_nbr_op)),
        p75_per_neighbor_1q_error=float(np.percentile(per_nbr_op, 75.0)),
    )


def _compute_drift_profile(
    t1_us: dict[int, float],
    t2_us: dict[int, float],
    p1q_iso: dict[int, float],
    p2q_cz: dict[tuple[int, int], float],
    ro_err: dict[int, float],
) -> EmpiricalDriftProfile:
    """Summarize each chip's actual empirical spatial heterogeneity over operational qubits/edges."""
    t1_arr = np.array(list(t1_us.values()), dtype=np.float64)
    t2_arr = np.array(list(t2_us.values()), dtype=np.float64)
    p1_op = np.array([v for v in p1q_iso.values() if v < 0.15], dtype=np.float64)
    if p1_op.size == 0:
        p1_op = np.array(list(p1q_iso.values()), dtype=np.float64)
    p2_op = np.array([v for v in p2q_cz.values() if v < 0.25], dtype=np.float64)
    if p2_op.size == 0:
        p2_op = np.array(list(p2q_cz.values()), dtype=np.float64)
    ro_op = np.array([v for v in ro_err.values() if v < 0.25], dtype=np.float64)
    if ro_op.size == 0:
        ro_op = np.array(list(ro_err.values()), dtype=np.float64)

    t1_q75, t1_q25 = np.percentile(t1_arr, [75.0, 25.0])
    t2_q75, t2_q25 = np.percentile(t2_arr, [75.0, 25.0])

    return EmpiricalDriftProfile(
        t1_us_min=float(np.min(t1_arr)),
        t1_us_p10=float(np.percentile(t1_arr, 10.0)),
        t1_us_median=float(np.median(t1_arr)),
        t1_us_max=float(np.max(t1_arr)),
        t1_us_iqr=float(t1_q75 - t1_q25),
        t2_us_min=float(np.min(t2_arr)),
        t2_us_p10=float(np.percentile(t2_arr, 10.0)),
        t2_us_median=float(np.median(t2_arr)),
        t2_us_max=float(np.max(t2_arr)),
        t2_us_iqr=float(t2_q75 - t2_q25),
        p1q_min=float(np.min(p1_op)),
        p1q_median=float(np.median(p1_op)),
        p1q_p90=float(np.percentile(p1_op, 90.0)),
        p1q_max=float(np.max(p1_op)),
        p2q_min=float(np.min(p2_op)),
        p2q_median=float(np.median(p2_op)),
        p2q_p75=float(np.percentile(p2_op, 75.0)),
        p2q_p90=float(np.percentile(p2_op, 90.0)),
        p2q_p95=float(np.percentile(p2_op, 95.0)),
        p2q_max=float(np.max(p2_op)),
        readout_err_min=float(np.min(ro_op)),
        readout_err_median=float(np.median(ro_op)),
        readout_err_p90=float(np.percentile(ro_op, 90.0)),
        readout_err_max=float(np.max(ro_op)),
    )


@lru_cache(maxsize=8)
def load_hardware_calibration(
    device_key: str,
    *,
    calibrations_dir: Path = CALIBRATIONS_DIR,
    verify_sha256: bool = True,
) -> HardwareCalibrationProfile:
    """Load and validate IQM Emerald (54q) or Rigetti Cepheus-1-108Q (107 active qubits)."""
    norm_key = device_key.lower().strip()
    if norm_key not in {"emerald", "emerald_54q", "cepheus", "cepheus_108q"}:
        raise ValueError(
            f"Unsupported graph-level calibration device {device_key!r}; "
            "expected 'emerald_54q'/'emerald' or 'cepheus_108q'/'cepheus'."
        )
    filename = DEVICE_FILE_MAP[norm_key]
    canonical_key = "emerald_54q" if "emerald" in norm_key else "cepheus_108q"
    cdir = Path(calibrations_dir)
    payload, actual_sha, _ = _verify_and_read_json(filename, cdir, verify_sha256)

    xtalk_model = extract_cepheus_crosstalk_model(cdir, verify_sha256)
    asymmetry_ratio = _emerald_readout_asymmetry_ratio(cdir, verify_sha256)

    dev = payload["device"]
    device_id = str(dev["id"])
    qubits_raw = payload["qubits"]
    active_qubits = tuple(sorted(_parse_qubit_index(k) for k in qubits_raw))
    active_set = set(active_qubits)

    t1_us: dict[int, float] = {}
    t2_us: dict[int, float] = {}
    p1q_iso: dict[int, float] = {}
    p1q_sim: dict[int, float] = {}
    ro_err: dict[int, float] = {}
    ro_cm: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
    native_cm = True
    has_iso_rb = False
    has_sim_rb = False

    for qkey, qdata in qubits_raw.items():
        qid = _parse_qubit_index(qkey)
        t1_val = float(qdata["t1"]["value"]) * 1e6
        t2_val = float(qdata["t2"]["value"]) * 1e6
        if t1_val <= 0.0 or t2_val <= 0.0:
            raise ValueError(f"Non-positive coherence time on {device_id} qubit {qid}: T1={t1_val}, T2={t2_val}")
        if t2_val > 2.0 * t1_val + 1e-6:
            raise ValueError(f"Unphysical T2 > 2*T1 on {device_id} qubit {qid}: T1={t1_val}, T2={t2_val}")
        t1_us[qid] = t1_val
        t2_us[qid] = t2_val

        ro_block = qdata["readout"]
        ro_fid = float(ro_block["fidelity"]["value"])
        if not (0.0 <= ro_fid <= 1.0):
            raise ValueError(f"Invalid readout fidelity {ro_fid} on {device_id} qubit {qid}")
        ro_err[qid] = 1.0 - ro_fid

        if "confusion_matrix" in ro_block:
            cm_raw = ro_block["confusion_matrix"]
            p00, p01 = float(cm_raw[0][0]), float(cm_raw[0][1])
            p10, p11 = float(cm_raw[1][0]), float(cm_raw[1][1])
            if abs((p00 + p01) - 1.0) > 1e-5 or abs((p10 + p11) - 1.0) > 1e-5:
                raise ValueError(f"Non-row-stochastic confusion matrix on {device_id} qubit {qid}: {cm_raw}")
            ro_cm[qid] = ((p00, p01), (p10, p11))
        else:
            native_cm = False
            ro_cm[qid] = _row_stochastic_confusion_from_fidelity(ro_fid, asymmetry_ratio)

        bmap = {
            b["protocol"]: float(b["fidelity"]["value"])
            for b in qdata.get("benchmarks", [])
            if "fidelity" in b and b["fidelity"].get("value") is not None
        }
        if "rb" in bmap:
            has_iso_rb = True
        if "simultaneous_rb" in bmap:
            has_sim_rb = True

        if "rb" in bmap and "simultaneous_rb" in bmap:
            p1q_iso[qid] = max(0.0, min(1.0, 1.0 - bmap["rb"]))
            p1q_sim[qid] = max(0.0, min(1.0, 1.0 - bmap["simultaneous_rb"]))
        elif "simultaneous_rb" in bmap:
            # Emerald reports simultaneous_rb directly; infer isolated 1Q RB baseline by dividing by
            # Cepheus's empirical median simultaneous error multiplier so simultaneous full load
            # recovers Emerald's measured simultaneous_rb exactly.
            e_sim = max(0.0, min(1.0, 1.0 - bmap["simultaneous_rb"]))
            p1q_sim[qid] = e_sim
            p1q_iso[qid] = e_sim / xtalk_model.median_error_multiplier
        elif "rb" in bmap:
            e_iso = max(0.0, min(1.0, 1.0 - bmap["rb"]))
            p1q_iso[qid] = e_iso
            p1q_sim[qid] = min(1.0, e_iso * xtalk_model.median_error_multiplier)
        else:
            raise ValueError(f"No 1Q RB benchmark on {device_id} qubit {qid}")

    p2q_cz: dict[tuple[int, int], float] = {}
    adj_sets: dict[int, set[int]] = {q: set() for q in active_qubits}
    for gate in payload["gates"]:
        if gate.get("name") != "cz":
            continue
        u = _parse_qubit_index(gate["qubits"][0])
        v = _parse_qubit_index(gate["qubits"][1])
        if u not in active_set or v not in active_set:
            raise ValueError(f"CZ edge ({u}, {v}) references inactive qubit on {device_id}")
        edge = (min(u, v), max(u, v))
        fid = float(gate["fidelity"]["value"])
        if not (0.0 <= fid <= 1.0):
            raise ValueError(f"Invalid CZ fidelity {fid} on edge {edge} of {device_id}")
        p2q_cz[edge] = 1.0 - fid
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    edges = tuple(sorted(p2q_cz.keys()))
    adjacency = {q: tuple(sorted(nbrs)) for q, nbrs in adj_sets.items()}
    gate_times = SUPERCONDUCTING_DEFAULT_GATE_TIMES_US[device_id]
    drift_profile = _compute_drift_profile(t1_us, t2_us, p1q_iso, p2q_cz, ro_err)

    return HardwareCalibrationProfile(
        key=canonical_key,
        device_id=device_id,
        vendor=str(dev["vendor"]),
        model=str(dev["model"]),
        captured_at=str(payload["snapshot"]["captured_at"]),
        source_file=filename,
        sha256=actual_sha,
        declared_num_qubits=int(dev["num_qubits"]),
        active_qubits=active_qubits,
        edges=edges,
        adjacency=adjacency,
        t1_us=t1_us,
        t2_us=t2_us,
        p1q_isolated=p1q_iso,
        p1q_simultaneous=p1q_sim,
        p2q_cz=p2q_cz,
        readout_err=ro_err,
        readout_confusion=ro_cm,
        readout_confusion_native=native_cm,
        has_isolated_rb=has_iso_rb,
        has_simultaneous_rb=has_sim_rb,
        gate_time_1q_us=float(gate_times["1q"]),
        gate_time_2q_us=float(gate_times["2q_cz"]),
        crosstalk_model=xtalk_model,
        drift_profile=drift_profile,
    )


@lru_cache(maxsize=4)
def load_forte_enterprise_calibration(
    *,
    calibrations_dir: Path = CALIBRATIONS_DIR,
    verify_sha256: bool = True,
) -> AggregateHardwareProfile:
    """Load and SHA-256 validate IonQ Forte Enterprise 1 (36q all-to-all aggregate calibration)."""
    payload, actual_sha, _ = _verify_and_read_json(
        "Forte-Enterprise-calibration.json", Path(calibrations_dir), verify_sha256
    )
    dev = payload["device"]
    agg = payload["aggregates"]
    t1_s = float(agg["qubits"]["t1"]["value"])
    t2_s = float(agg["qubits"]["t2"]["value"])
    if t1_s <= 0.0 or t2_s <= 0.0 or t2_s > 2.0 * t1_s + 1e-6:
        raise ValueError(f"Invalid Forte coherence times: T1={t1_s}s, T2={t2_s}s")

    return AggregateHardwareProfile(
        key="forte_enterprise_36q",
        device_id=str(dev["id"]),
        vendor=str(dev["vendor"]),
        model=str(dev["model"]),
        captured_at=str(payload["snapshot"]["captured_at"]),
        source_file="Forte-Enterprise-calibration.json",
        sha256=actual_sha,
        num_qubits=int(dev["num_qubits"]),
        t1_s=t1_s,
        t2_s=t2_s,
        readout_fidelity=float(agg["readout"]["fidelity"]["value"]),
        readout_duration_us=float(agg["readout"]["duration"]["value"]) * 1e6,
        gate_1q_fidelity=float(agg["gates_1q"]["fidelity"]["value"]),
        gate_1q_duration_us=float(agg["gates_1q"]["duration"]["value"]) * 1e6,
        gate_2q_fidelity=float(agg["gates_2q"]["fidelity"]["value"]),
        gate_2q_duration_us=float(agg["gates_2q"]["duration"]["value"]) * 1e6,
        reset_duration_us=float(agg["ops"]["reset_duration"]["value"]) * 1e6,
    )


def load_all_verified_calibrations(
    *,
    calibrations_dir: Path = CALIBRATIONS_DIR,
    verify_sha256: bool = True,
) -> dict[str, HardwareCalibrationProfile | AggregateHardwareProfile]:
    """Load and SHA-256 verify all three live 2026-12-02 hardware calibration snapshots."""
    return {
        "emerald_54q": load_hardware_calibration(
            "emerald_54q", calibrations_dir=calibrations_dir, verify_sha256=verify_sha256
        ),
        "cepheus_108q": load_hardware_calibration(
            "cepheus_108q", calibrations_dir=calibrations_dir, verify_sha256=verify_sha256
        ),
        "forte_enterprise_36q": load_forte_enterprise_calibration(
            calibrations_dir=calibrations_dir, verify_sha256=verify_sha256
        ),
    }
