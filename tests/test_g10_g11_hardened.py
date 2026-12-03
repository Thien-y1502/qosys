"""Comprehensive Q1 peer-review hardening test suite for G10-G11 (Workstream H3).

Verifies:
  1. SHA-256 verified loading & physical validation of real 2026-12-02 hardware calibration
     snapshots (IQM Emerald 54q, Rigetti Cepheus-1-108Q 107 active qubits, IonQ Forte 36q).
  2. Exact equivalence of tensor-contraction Kraus channels against explicit matrix Pauli/Kraus sums,
     exact row-stochastic readout confusion matrix orientation (M^T), and mirror-circuit identity.
  3. Complete removal of tautological `isolation_score` (+0.40 cap bonus), hardcoded latency
     literals, and arbitrary synthetic error angles.
  4. Zero identical baseline rows across all 9 primary policies on both Emerald 54q and Cepheus 108q.
  5. Genuine wall-clock CPU overhead via `time.perf_counter_ns()` (> 0, naturally variable,
     with QOSys_full measurably above unverified B3_unverified_qos).
  6. Honest R2 fairness of 1-line TTL refresh challengers (`B5_plus_ttl`, `B6_plus_ttl`),
     R3 utilization-vs-crosstalk Pareto frontier, and all 4 single-mechanism ablations.
  7. Bit-for-bit reproducibility of all deterministic quantum/policy metrics across fixed seeds.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from qosys_eval.contract import REPO_ROOT
from qosys_eval.g10_g11 import (
    BASELINE_POLICIES,
    run_g10_g11_benchmark,
)
from qosys_eval.hardware_calibrations import (
    CALIBRATIONS_DIR,
    PINNED_CALIBRATION_SHA256,
    extract_cepheus_crosstalk_model,
    load_all_verified_calibrations,
    load_forte_enterprise_calibration,
    load_hardware_calibration,
)
from qosys_eval.sim_engine import (
    ABLATION_POLICIES,
    HARDENED_DEVICES,
    HARDENED_REGIMES,
    PRIMARY_POLICIES,
    TenantWorkload,
    _apply_1q_damping_tensor,
    _apply_1q_depolarizing_tensor,
    _apply_2q_depolarizing_tensor,
    _apply_readout_confusion_tensor,
    _generate_tenant_circuit,
    simulate_tenant_density_matrix,
    snapshot_from_hardware_profile,
)


@pytest.fixture(scope="module")
def hardened_benchmark_result(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run paired hardened benchmark across Emerald 54q and Cepheus 108q once for module assertions."""
    out_dir = tmp_path_factory.mktemp("g10_g11_hardened_out")
    res = run_g10_g11_benchmark(
        output_dir=out_dir,
        quick=True,
        n_episodes_override=12,
        shots_override=512,
    )
    res["_output_dir"] = out_dir
    return res


# =============================================================================
# 1. Real Hardware Calibration JSON SHA-256 Loading & Validation
# =============================================================================


def test_hardware_calibration_sha256_and_physics_bounds(tmp_path: Path) -> None:
    all_cals = load_all_verified_calibrations(verify_sha256=True)
    assert set(all_cals.keys()) == {"emerald_54q", "cepheus_108q", "forte_enterprise_36q"}

    em = load_hardware_calibration("emerald_54q", verify_sha256=True)
    assert em.device_id == "aws:iqm:qpu:emerald"
    assert em.sha256 == PINNED_CALIBRATION_SHA256["Emerald-calibration.json"]
    assert em.declared_num_qubits == 54
    assert len(em.active_qubits) == 54
    assert len(em.edges) == 88
    assert em.readout_confusion_native is True
    for q in em.active_qubits:
        assert em.t1_us[q] > 0.0 and em.t2_us[q] > 0.0
        assert em.t2_us[q] <= 2.0 * em.t1_us[q] + 1e-6
        cm = em.readout_confusion[q]
        assert abs((cm[0][0] + cm[0][1]) - 1.0) < 1e-6
        assert abs((cm[1][0] + cm[1][1]) - 1.0) < 1e-6

    ce = load_hardware_calibration("cepheus_108q", verify_sha256=True)
    assert ce.device_id == "aws:rigetti:qpu:cepheus-1-108q"
    assert ce.sha256 == PINNED_CALIBRATION_SHA256["Cepheus-1-108Q-calibration.json"]
    assert ce.declared_num_qubits == 108
    assert len(ce.active_qubits) == 107
    assert 8 not in ce.active_qubits  # Qubit $8 is offline in real 2026-12-02 snapshot
    assert len(ce.edges) == 193
    assert ce.has_isolated_rb is True and ce.has_simultaneous_rb is True

    # Empirical crosstalk model derived strictly from Cepheus rb vs simultaneous_rb
    xt = extract_cepheus_crosstalk_model(verify_sha256=True)
    assert xt.n_total_paired_qubits == 107
    assert xt.n_operational_qubits == 102
    assert 2.0 < xt.median_error_multiplier < 2.2
    assert 2.4 < xt.p75_error_multiplier < 2.6
    assert xt.median_delta_1q_error > 0.001
    assert xt.median_per_neighbor_1q_error > 0.0003

    forte = load_forte_enterprise_calibration(verify_sha256=True)
    assert forte.device_id == "aws:ionq:qpu:forte-enterprise-1"
    assert forte.sha256 == PINNED_CALIBRATION_SHA256["Forte-Enterprise-calibration.json"]
    assert forte.num_qubits == 36
    assert forte.gate_1q_duration_us == pytest.approx(63.0)
    assert forte.gate_2q_duration_us == pytest.approx(650.0)

    # Tampered calibration file MUST fail closed on SHA-256 verification
    tamper_dir = tmp_path / "tampered_cals"
    tamper_dir.mkdir()
    for fname in PINNED_CALIBRATION_SHA256:
        shutil.copy2(CALIBRATIONS_DIR / fname, tamper_dir / fname)
    em_path = tamper_dir / "Emerald-calibration.json"
    em_path.write_text(em_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    load_hardware_calibration.cache_clear()
    try:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            load_hardware_calibration("emerald_54q", calibrations_dir=tamper_dir, verify_sha256=True)
    finally:
        load_hardware_calibration.cache_clear()


# =============================================================================
# 2. Exact Mathematical Verification of Kraus Channels & Readout Orientation
# =============================================================================


def test_exact_kraus_channels_and_mirror_identity() -> None:
    rng = np.random.default_rng(12345)
    n = 3
    dim = 1 << n
    # Build random valid density matrix rho = A A^dag / Tr(A A^dag)
    mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = mat @ mat.conj().T
    rho /= np.trace(rho)

    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def embed_1q(op: np.ndarray, q: int) -> np.ndarray:
        out = op if q == 0 else I2
        for k in range(1, n):
            out = np.kron(out, op if k == q else I2)
        return out

    # 1. Compare 1Q depolarizing tensor vs explicit Pauli sum
    p1 = 0.09
    lam1 = (4.0 / 3.0) * p1
    ref_1q = (1.0 - p1) * rho + (p1 / 3.0) * sum(
        embed_1q(P, 1) @ rho @ embed_1q(P, 1).conj().T for P in (X, Y, Z)
    )
    fast_1q = _apply_1q_depolarizing_tensor(rho.reshape((2,) * (2 * n)), 1, n, lam1).reshape((dim, dim))
    assert np.allclose(fast_1q, ref_1q, atol=1e-13)
    assert abs(np.trace(fast_1q) - 1.0) < 1e-13

    # 2. Compare 2Q depolarizing tensor vs explicit 15-Pauli sum
    p2 = 0.12
    lam2 = (16.0 / 15.0) * p2
    paulis = (I2, X, Y, Z)
    ref_2q = (1.0 - p2) * rho
    for i, pa in enumerate(paulis):
        for j, pb in enumerate(paulis):
            if i == 0 and j == 0:
                continue
            mats = [pa if q == 0 else (pb if q == 2 else I2) for q in range(n)]
            op = mats[0]
            for m in mats[1:]:
                op = np.kron(op, m)
            ref_2q = ref_2q + (p2 / 15.0) * (op @ rho @ op.conj().T)
    fast_2q = _apply_2q_depolarizing_tensor(rho.reshape((2,) * (2 * n)), 0, 2, n, lam2).reshape((dim, dim))
    assert np.allclose(fast_2q, ref_2q, atol=1e-13)
    assert abs(np.trace(fast_2q) - 1.0) < 1e-13

    # 3. Compare 1Q amplitude + pure-phase damping vs explicit Kraus operators K0, K1, P0, P1
    tau, t1, t2 = 0.25, 35.0, 14.0
    g1 = 1.0 - math.exp(-tau / t1)
    gphi = 1.0 - math.exp(-tau * ((1.0 / t2) - (1.0 / (2.0 * t1))))
    k0 = embed_1q(np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g1)]], dtype=np.complex128), 2)
    k1 = embed_1q(np.array([[0.0, math.sqrt(g1)], [0.0, 0.0]], dtype=np.complex128), 2)
    p0 = embed_1q(np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gphi)]], dtype=np.complex128), 2)
    p1_op = embed_1q(np.array([[0.0, 0.0], [0.0, math.sqrt(gphi)]], dtype=np.complex128), 2)
    tmp = k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T
    ref_damp = p0 @ tmp @ p0.conj().T + p1_op @ tmp @ p1_op.conj().T
    fast_damp = _apply_1q_damping_tensor(rho.reshape((2,) * (2 * n)), 2, n, tau, t1, t2).reshape((dim, dim))
    assert np.allclose(fast_damp, ref_damp, atol=1e-13)
    eigvals = np.linalg.eigvalsh(fast_damp)
    assert np.all(eigvals >= -1e-12)

    # 4. Exact Emerald readout confusion orientation (row-stochastic M => p_meas = M^T @ p_true)
    em = load_hardware_calibration("emerald_54q")
    cm0 = em.readout_confusion[0]  # ((0.995, 0.005), (0.0094, 0.9906))
    p_prep0 = _apply_readout_confusion_tensor(np.array([1.0, 0.0]), (cm0,))
    p_prep1 = _apply_readout_confusion_tensor(np.array([0.0, 1.0]), (cm0,))
    assert np.allclose(p_prep0, [cm0[0][0], cm0[0][1]], atol=1e-12)
    assert np.allclose(p_prep1, [cm0[1][0], cm0[1][1]], atol=1e-12)

    # 5. Mirror circuit U^dagger U |0000> recovers |0000> under noiseless ideal evolution,
    #    and suffers strictly positive crosstalk fidelity drop under active distance-1 neighbors.
    em_snap = snapshot_from_hardware_profile(em)
    for kind in ("qaoa_2layer", "vqe_hea_3layer", "ghz_echo"):
        gates = _generate_tenant_circuit(4, kind, np.random.default_rng(77))
        wl = TenantWorkload("t0", 4, kind, gates, 1.0)
        path4 = (0, 1, 5, 6)
        sim_iso = simulate_tenant_density_matrix(wl, path4, em_snap, (0, 0, 0, 0), 1024, np.random.default_rng(7))
        sim_xt = simulate_tenant_density_matrix(wl, path4, em_snap, (2, 2, 2, 2), 1024, np.random.default_rng(7))
        assert 0.5 < sim_iso["state_fidelity"] < 1.0
        assert sim_xt["analytic_readout_fidelity"] < sim_iso["analytic_readout_fidelity"]


# =============================================================================
# 3. Zero Tautological isolation_score & Zero Arbitrary Constants / Modeled Latencies
# =============================================================================


def test_zero_tautological_isolation_and_no_magic_constants(hardened_benchmark_result: dict) -> None:
    sim_src = (REPO_ROOT / "src" / "qosys_eval" / "sim_engine.py").read_text(encoding="utf-8")
    g10_src = (REPO_ROOT / "src" / "qosys_eval" / "g10_g11.py").read_text(encoding="utf-8")

    # AST + source audit verifying zero tautological isolation_score, zero +0.40 bonus,
    # zero modeled latency literals, and zero invented error rotation angles.
    prohibited_names = {"isolation_score", "cap_enforced", "verify_overhead_ns", "delta_theta"}
    for fname, src in (("sim_engine.py", sim_src), ("g10_g11.py", g10_src)):
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in prohibited_names, f"Prohibited identifier {node.id!r} in {fname}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Exclude module/function docstrings from string-key check by only flagging exact metric keys
                assert node.value != "isolation_score", f"Found isolation_score key in {fname}"
                assert node.value != "isolation_score_mean", f"Found isolation_score_mean key in {fname}"
        assert "0.40 * cap_enforced" not in src, f"Found +0.40 cap bonus in {fname}"
        assert "220_000" not in src, f"Found hardcoded 220us latency literal in {fname}"
        assert "0.17 + 1.2" not in src, f"Found invented delta_theta formula in {fname}"
        assert "_rz(0.45)" not in src and "_rx(0.75)" not in src, f"Found invented RZ(0.45)/RX(0.75) in {fname}"

    required_ep_keys = {
        "mean_tenant_fidelity",
        "crosstalk_fidelity_drop",
        "unauthorized_block_rate",
        "contract_violation_rate",
        "measured_control_overhead_us",
        "batch_utilization",
    }
    for ep in hardened_benchmark_result["episodes"]:
        assert required_ep_keys.issubset(ep.keys())
        assert "isolation_score" not in ep
        for k, v in ep.items():
            if isinstance(v, float):
                assert math.isfinite(v), f"Non-finite episode value {k}={v}"

    for row in hardened_benchmark_result["rows"]:
        assert "isolation_score_mean" not in row
        assert "isolation_score" not in row
        for k, v in row.items():
            if isinstance(v, float):
                assert math.isfinite(v), f"Non-finite summary value {k}={v}"


# =============================================================================
# 4. Zero Identical Baseline Rows & Full Policy Differentiation
# =============================================================================


def test_zero_identical_baselines_and_clean_policy_differentiation(hardened_benchmark_result: dict) -> None:
    res = hardened_benchmark_result
    assert tuple(res["devices"]) == HARDENED_DEVICES
    assert tuple(res["regimes"]) == HARDENED_REGIMES
    assert tuple(res["policies"]) == PRIMARY_POLICIES
    assert tuple(res["ablation_policies"]) == ABLATION_POLICIES

    rows_by_drm = {(r["device"], r["regime"], r["method"]): r for r in res["rows"]}

    for dev in HARDENED_DEVICES:
        # Compare full R1-R4 metric signatures EXCLUDING wall-clock timing to ensure
        # differentiation is genuine algorithmic/physical behavior, not CPU timing jitter!
        signatures: dict[str, tuple] = {}
        for pol in PRIMARY_POLICIES:
            sig = tuple(
                (
                    round(rows_by_drm[(dev, reg, pol)]["mean_tenant_fidelity_mean"], 5),
                    round(rows_by_drm[(dev, reg, pol)]["crosstalk_fidelity_drop_mean"], 6),
                    round(rows_by_drm[(dev, reg, pol)]["unauthorized_block_rate_mean"], 5),
                    round(rows_by_drm[(dev, reg, pol)]["contract_violation_rate_mean"], 5),
                    round(rows_by_drm[(dev, reg, pol)]["batch_utilization_mean"], 5),
                )
                for reg in HARDENED_REGIMES
            )
            signatures[pol] = sig

        for i, p1 in enumerate(PRIMARY_POLICIES):
            for p2 in PRIMARY_POLICIES[i + 1 :]:
                assert signatures[p1] != signatures[p2], (
                    f"Duplicate baseline rows detected on {dev}: {p1} == {p2}"
                )

        # Specific architectural separation checks
        for reg in HARDENED_REGIMES:
            b1 = rows_by_drm[(dev, reg, "B1_trust_driver_serial")]
            b4 = rows_by_drm[(dev, reg, "B4_fifo_greedy_packing")]
            b3 = rows_by_drm[(dev, reg, "B3_unverified_qos")]
            qf = rows_by_drm[(dev, reg, "QOSys_full")]

            assert b1["crosstalk_fidelity_drop_mean"] == 0.0
            assert b1["batch_utilization_mean"] <= 0.21
            assert b4["batch_utilization_mean"] == pytest.approx(1.0)
            assert b4["crosstalk_fidelity_drop_mean"] > 0.005

            assert qf["crosstalk_fidelity_drop_mean"] == 0.0
            assert qf["unauthorized_block_rate_mean"] == pytest.approx(1.0)
            assert qf["contract_violation_rate_mean"] == pytest.approx(0.0)

            # B3_unverified_qos matches QOSys_full on physical allocation/fidelity/crosstalk,
            # while failing security verification & capability scoping.
            assert b3["mean_tenant_fidelity_mean"] == pytest.approx(qf["mean_tenant_fidelity_mean"], abs=1e-9)
            assert b3["crosstalk_fidelity_drop_mean"] == 0.0
            assert b3["unauthorized_block_rate_mean"] == 0.0


# =============================================================================
# 5. Genuine Measured Wall-Clock Control-Plane Overhead
# =============================================================================


def test_measured_wall_clock_overhead_is_real_and_variable(hardened_benchmark_result: dict) -> None:
    episodes = hardened_benchmark_result["episodes"]
    by_drm: dict[tuple[str, str, str], list[float]] = {}
    for ep in episodes:
        ovh = ep["measured_control_overhead_us"]
        assert ovh > 0.0, f"Non-positive measured overhead: {ep}"
        by_drm.setdefault((ep["device"], ep["regime"], ep["method"]), []).append(ovh)

    # Verify natural variation across episodes (not a hardcoded constant literal!)
    for (dev, reg, method), vals in by_drm.items():
        assert len(set(round(v, 3) for v in vals)) > 1, (
            f"Suspicious constant overhead for {dev}/{reg}/{method}: {vals}"
        )

    rows_by_drm = {(r["device"], r["regime"], r["method"]): r for r in hardened_benchmark_result["rows"]}
    for dev in HARDENED_DEVICES:
        # B2_static_partition (O(1) table lookup) & B4_fifo_greedy_packing must be faster than full QOSys
        r1_b2 = rows_by_drm[(dev, "R1_adversarial_tamper", "B2_static_partition")]["measured_control_overhead_us_mean"]
        r1_b4 = rows_by_drm[(dev, "R1_adversarial_tamper", "B4_fifo_greedy_packing")]["measured_control_overhead_us_mean"]
        r1_b3 = rows_by_drm[(dev, "R1_adversarial_tamper", "B3_unverified_qos")]["measured_control_overhead_us_mean"]
        r1_qf = rows_by_drm[(dev, "R1_adversarial_tamper", "QOSys_full")]["measured_control_overhead_us_mean"]
        assert r1_b2 < r1_qf
        assert r1_b4 < r1_qf
        # QOSys_full runs the exact same allocator as B3_unverified_qos PLUS live SHA-256 + capability + receipt verification
        assert r1_qf > r1_b3


# =============================================================================
# 6. Fair B5_plus_ttl / B6_plus_ttl Challengers in R2
# =============================================================================


def test_r2_ttl_challengers_fairness_and_honest_reporting(hardened_benchmark_result: dict) -> None:
    rows_by_drm = {(r["device"], r["regime"], r["method"]): r for r in hardened_benchmark_result["rows"]}
    for dev in HARDENED_DEVICES:
        r2_b5 = rows_by_drm[(dev, "R2_calibration_drift", "B5_qos_style")]
        r2_b5_ttl = rows_by_drm[(dev, "R2_calibration_drift", "B5_plus_ttl")]
        r2_b6 = rows_by_drm[(dev, "R2_calibration_drift", "B6_hyperq_style")]
        r2_b6_ttl = rows_by_drm[(dev, "R2_calibration_drift", "B6_plus_ttl")]
        r2_qf = rows_by_drm[(dev, "R2_calibration_drift", "QOSys_full")]

        # 1-line TTL refresh genuinely improves R2 fidelity over stale B5/B6 and eliminates stale violations
        assert r2_b5_ttl["mean_tenant_fidelity_mean"] > r2_b5["mean_tenant_fidelity_mean"] + 0.005
        assert r2_b6_ttl["mean_tenant_fidelity_mean"] > r2_b6["mean_tenant_fidelity_mean"] + 0.005
        assert r2_b5_ttl["stale_cal_violation_rate_mean"] == 0.0
        assert r2_b6_ttl["stale_cal_violation_rate_mean"] == 0.0
        assert r2_b5["stale_cal_violation_rate_mean"] > 0.5
        assert r2_b6["stale_cal_violation_rate_mean"] > 0.5

        # Honest fairness check: B5_plus_ttl & B6_plus_ttl match or closely approach QOSys_full on R2 fidelity
        assert abs(r2_qf["mean_tenant_fidelity_mean"] - r2_b5_ttl["mean_tenant_fidelity_mean"]) < 0.02
        assert abs(r2_qf["mean_tenant_fidelity_mean"] - r2_b6_ttl["mean_tenant_fidelity_mean"]) < 0.02

    neg_ids = {nc["id"] for nc in hardened_benchmark_result["negative_cases"]}
    assert "NEG_R2_ttl_challenger_parity_emerald_54q" in neg_ids
    assert "NEG_R2_ttl_challenger_parity_cepheus_108q" in neg_ids


# =============================================================================
# 7. R3 Crosstalk Pareto Frontier & 4 Single-Mechanism Ablations
# =============================================================================


def test_r3_crosstalk_pareto_and_four_ablations(hardened_benchmark_result: dict) -> None:
    rows_by_drm = {(r["device"], r["regime"], r["method"]): r for r in hardened_benchmark_result["rows"]}

    # On Emerald 54q with 8x4q=32 active qubits, 1-hop buffer exposes honest utilization tradeoff
    em_r3_qf = rows_by_drm[("emerald_54q", "R3_multitenant_crosstalk", "QOSys_full")]
    em_r3_b5 = rows_by_drm[("emerald_54q", "R3_multitenant_crosstalk", "B5_plus_ttl")]
    em_r3_b6 = rows_by_drm[("emerald_54q", "R3_multitenant_crosstalk", "B6_plus_ttl")]
    em_r3_b1 = rows_by_drm[("emerald_54q", "R3_multitenant_crosstalk", "B1_trust_driver_serial")]

    assert em_r3_qf["crosstalk_fidelity_drop_mean"] == 0.0
    assert em_r3_b1["crosstalk_fidelity_drop_mean"] == 0.0
    assert em_r3_b1["batch_utilization_mean"] < em_r3_qf["batch_utilization_mean"] < em_r3_b5["batch_utilization_mean"]
    assert em_r3_b5["crosstalk_fidelity_drop_mean"] < em_r3_b6["crosstalk_fidelity_drop_mean"]

    # On Cepheus 108q, soft crosstalk (B5) beats disjoint-no-crosstalk (B6) and greedy (B4)
    ce_r3_qf = rows_by_drm[("cepheus_108q", "R3_multitenant_crosstalk", "QOSys_full")]
    ce_r3_b5 = rows_by_drm[("cepheus_108q", "R3_multitenant_crosstalk", "B5_plus_ttl")]
    ce_r3_b6 = rows_by_drm[("cepheus_108q", "R3_multitenant_crosstalk", "B6_plus_ttl")]
    ce_r3_b4 = rows_by_drm[("cepheus_108q", "R3_multitenant_crosstalk", "B4_fifo_greedy_packing")]
    assert ce_r3_qf["crosstalk_fidelity_drop_mean"] == 0.0
    assert 0.0 < ce_r3_b5["crosstalk_fidelity_drop_mean"] < ce_r3_b6["crosstalk_fidelity_drop_mean"] < ce_r3_b4["crosstalk_fidelity_drop_mean"]

    # All 4 single-mechanism ablations isolate their target mechanism cleanly on both devices
    abl_by_dv = {(a["device"], a["ablation_variant"]): a for a in hardened_benchmark_result["ablations"]}
    for dev in HARDENED_DEVICES:
        a1 = abl_by_dv[(dev, "A1_no_verify")]
        a2 = abl_by_dv[(dev, "A2_no_buffer")]
        a3 = abl_by_dv[(dev, "A3_no_cal_refresh")]
        a4 = abl_by_dv[(dev, "A4_no_cap_scoping")]

        assert a1["qosys_full_mean"] == pytest.approx(1.0) and a1["ablation_mean"] < 0.7
        assert a4["qosys_full_mean"] == pytest.approx(1.0) and a4["ablation_mean"] < 0.7
        assert a2["qosys_full_mean"] == 0.0 and a2["ablation_mean"] > 0.001
        assert a3["qosys_full_mean"] > a3["ablation_mean"] + 0.005


# =============================================================================
# 8. Exact Reproducibility Across Fixed Seeds & Export Artifact Verification
# =============================================================================


def test_exact_reproducibility_across_fixed_seeds(hardened_benchmark_result: dict, tmp_path: Path) -> None:
    # Verify CSV & JSON artifacts written by hardened_benchmark_result
    out_dir: Path = hardened_benchmark_result["_output_dir"]
    for fname in (
        "g10_g11_episodes.csv",
        "axis1_g10_calibration_drift.csv",
        "axis2_g11_multitenant_isolation.csv",
        "ablations.csv",
        "hardware_calibration_provenance.json",
    ):
        fp = out_dir / fname
        assert fp.is_file() and fp.stat().st_size > 0

    with (out_dir / "axis1_g10_calibration_drift.csv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        assert "isolation_score_mean" not in reader.fieldnames
        assert "measured_control_overhead_us_mean" in reader.fieldnames

    prov = json.loads((out_dir / "hardware_calibration_provenance.json").read_text(encoding="utf-8"))
    assert prov["devices_evaluated"]["emerald_54q"]["sha256"] == PINNED_CALIBRATION_SHA256["Emerald-calibration.json"]
    assert prov["devices_evaluated"]["cepheus_108q"]["sha256"] == PINNED_CALIBRATION_SHA256["Cepheus-1-108Q-calibration.json"]

    # Run two independent runs with identical seeds and verify bit-for-bit reproducibility
    # for all deterministic simulation & policy fields (while wall-clock CPU overhead > 0).
    run_a = run_g10_g11_benchmark(output_dir=tmp_path / "run_a", quick=True, n_episodes_override=6, shots_override=256)
    run_b = run_g10_g11_benchmark(output_dir=tmp_path / "run_b", quick=True, n_episodes_override=6, shots_override=256)

    assert len(run_a["episodes"]) == len(run_b["episodes"])
    det_fields = (
        "device",
        "regime",
        "episode_id",
        "method",
        "seed",
        "mean_tenant_fidelity",
        "crosstalk_fidelity_drop",
        "unauthorized_block_rate",
        "contract_violation_rate",
        "batch_utilization",
        "mean_state_fidelity",
        "stale_cal_violation_rate",
        "unbuffered_lease_violation_rate",
        "unverified_tamper_violation_rate",
        "n_epochs",
        "chip_qubit_utilization",
        "jain_fairness",
    )
    for ea, eb in zip(run_a["episodes"], run_b["episodes"], strict=True):
        for f in det_fields:
            assert ea[f] == eb[f], f"Non-reproducible field {f} on {ea['device']}/{ea['regime']}/{ea['method']}"
        assert ea["measured_control_overhead_us"] > 0.0
        assert eb["measured_control_overhead_us"] > 0.0

    assert len(BASELINE_POLICIES) == 8
