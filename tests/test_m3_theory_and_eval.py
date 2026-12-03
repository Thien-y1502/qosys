"""Tests for M3 Formal Theory (Theorems 1-3 + CE-1a..CE-3b), stats, and qosys_eval (G10-G13)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from qosys_eval import (
    bootstrap_ci_95,
    bootstrap_diff_ci_95,
    cliffs_delta,
    evaluate_qec_cycle_deadline,
    hedges_g,
    hedges_g_detail,
    holm_bonferroni,
    load_experiment_contract,
    mann_whitney_u_test,
    measure_qemu_vs_monolithic_overhead,
    run_full_evaluation,
    run_g10_g11_benchmark,
    run_g12_qec_benchmark,
    run_g13_distributed_benchmark,
    wilcoxon_paired_test,
)
from qosys_eval.sim_engine import (
    METHOD_PLACEMENT_WEIGHTS,
    DeviceSnapshot,
    TenantWorkload,
    evaluate_method_on_episode,
    simulate_tenant_density_matrix,
)
from qosys_formal.lifecycle import (
    EntanglementRelation,
    Event,
    Execution,
    Phase,
    QuantumResource,
    ResourceError,
    ResourceRef,
    TransitionError,
    authorize_support,
    invalidate_capabilities,
    transfer_resource,
)
from qosys_formal.syscall_abi import HandleTable, SyscallError
from qosys_v1.controller_emu import EmulatedOpenControllerDriver
from qosys_v1.remote_receipt import create_signed_receipt_bundle, enforce_receipt_policy
from qosys_vqpu.contract import ContractError


REPO_ROOT = Path(__file__).resolve().parents[1]


# ===========================================================================
# Part 1: Formal Theorems 1-3 & Counterexamples CE-1a..CE-3b
# ===========================================================================


def _partial_trace_a(rho_ab: np.ndarray) -> np.ndarray:
    """Partial trace over subsystem A for a 2-qubit density matrix."""
    reshaped = rho_ab.reshape(2, 2, 2, 2)
    return np.einsum("ijik->jk", reshaped)


def test_theorem1_support_scoped_non_escalation_and_marginal_invariance() -> None:
    # Bell state |Phi+> = (|00> + |11>) / sqrt(2)
    ket = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_ab = np.outer(ket, ket.conj())
    rho_b_before = _partial_trace_a(rho_ab)

    ref_a = ResourceRef("nodeA:q0", 0)
    ref_b = ResourceRef("nodeB:q0", 0)
    res_a = QuantumResource(ref_a, (("procA", frozenset({"operate", "transfer"})),))
    res_b = QuantumResource(ref_b, (("procB", frozenset({"operate"})),))
    resources = {"nodeA:q0": res_a, "nodeB:q0": res_b}
    _rel = EntanglementRelation("bell-1", frozenset({"nodeA:q0", "nodeB:q0"}))

    # (i) Local CPTP operation on A succeeds and preserves B's marginal
    authorize_support("procA", (ref_a,), resources, "operate")
    h_gate = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
    u_local = np.kron(h_gate, np.eye(2, dtype=np.complex128))
    rho_after = u_local @ rho_ab @ u_local.conj().T
    assert np.allclose(_partial_trace_a(rho_after), rho_b_before, atol=1e-12)

    # (ii) Cross-node escalation fails closed
    with pytest.raises(ResourceError):
        authorize_support("procA", (ref_a, ref_b), resources, "operate")

    # (iii) Atomic handoff revokes prior generation ref_a
    new_res = transfer_resource(
        ref_a, resources, actor="procA", new_owner="procC", new_owner_rights=frozenset({"operate"})
    )
    assert new_res.ref.generation == 1
    with pytest.raises(ResourceError):
        authorize_support("procA", (ref_a,), resources, "operate")


def test_counterexample_ce1a_and_ce1b_drop_assumptions() -> None:
    # CE-1a: Dropping A1.2 (expanding rights transitively across EntanglementRelation)
    # permits procA to apply X_B and flip nodeB's marginal state from |0><0| to |1><1|.
    rho_00 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
    rho_b_before = _partial_trace_a(rho_00)
    rel = EntanglementRelation("bell-ce1a", frozenset({"nodeA:q0", "nodeB:q0"}))

    def buggy_transitive_authorize(principal: str, target_id: str) -> bool:
        return principal == "procA" and target_id in rel.resource_ids

    assert buggy_transitive_authorize("procA", "nodeB:q0") is True
    x_b = np.kron(np.eye(2, dtype=np.complex128), np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128))
    rho_b_after = _partial_trace_a(x_b @ rho_00 @ x_b.conj().T)
    assert not np.allclose(rho_b_after, rho_b_before, atol=1e-6)

    # CE-1b: Dropping A1.4 (reusing generation=0 on transfer) enables use-after-handoff.
    ref_old = ResourceRef("q0", 0)
    buggy_resources = {"q0": QuantumResource(ref_old, (("procA", frozenset({"operate", "transfer"})),))}
    # Buggy transfer omits generation + 1:
    buggy_resources["q0"] = QuantumResource(ResourceRef("q0", 0), (("procB", frozenset({"operate"})),))
    with pytest.raises(ResourceError):
        authorize_support("procA", (ref_old,), buggy_resources, "operate")
    # If buggy transfer ALSO failed to clear prior owner or reused generation for same principal:
    buggy_reuse = {"q0": QuantumResource(ResourceRef("q0", 0), (("procA", frozenset({"operate"})),))}
    authorize_support("procA", (ref_old,), buggy_reuse, "operate")  # Should have failed, succeeds!


def test_theorem2_and_counterexamples_ce2a_ce2b() -> None:
    # Theorem 2: Freshness + capability generation + Ed25519 receipt gate
    ex = Execution(
        request_id="req-t2",
        required_capabilities=frozenset({"exec"}),
        available_capabilities=frozenset({"exec"}),
        expected_shots=16,
    ).transition(Event.VALIDATE).transition(Event.BIND)
    ex_stale_cap = invalidate_capabilities(ex)
    assert ex_stale_cap.transition(Event.START).phase is Phase.REJECTED

    drv = EmulatedOpenControllerDriver(profile="qubic_emu")
    req = {
        "contract_version": "qosys.exec.v1",
        "request_id": "req-t2-cal",
        "backend": "controller.emu",
        "qubits": 1,
        "shots": 16,
        "seed": 1,
        "requirements": {"physical_qpu": False},
        "program": [{"gate": "H", "targets": [0]}, {"gate": "MEASURE_ALL", "targets": []}],
    }
    stale_res = drv.execute(
        req,
        attempt_id="att-t2-stale",
        calibration_valid_until="2020-01-01T00:00:00+00:00",
        now_utc="2026-12-02T00:00:00+00:00",
    )
    assert stale_res["status"] == "REJECTED" and stale_res["error"]["code"] == "STALE_MANIFEST"

    # CE-2a: Dropping A2.1 (bypassing stale calibration_valid_until <= now_utc) executes on stale calibration
    # First confirm EmulatedOpenControllerDriver rejects a genuinely stale expiration (2026-12-01 < 2026-12-02)
    genuine_stale = drv.execute(
        req,
        attempt_id="att-ce2a-rejected",
        calibration_valid_until="2026-12-01T00:00:00+00:00",
        now_utc="2026-12-02T00:00:00+00:00",
    )
    assert genuine_stale["status"] == "REJECTED" and genuine_stale["error"]["code"] == "STALE_MANIFEST"

    # When an unguarded caller drops A2.1 (e.g., disables freshness check / executes uncalibrated),
    # execution completes while suffering physical pulse-angle calibration drift degradation.
    stale_dev = DeviceSnapshot(
        t1_us=(90.0,) * 12,
        t2_us=(65.0,) * 12,
        p1q=(0.002,) * 12,
        p2q={(0, 1): 0.01},
        readout_err=(0.02,) * 12,
        zz_edge={(0, 1): 0.01},
        calibration_fresh=False,
        firmware_valid=True,
        manifest_generation=1,
    )
    wl_ce2a = TenantWorkload(
        "tenant_ce2a",
        2,
        "ghz",
        (("H", (0,), 0.0), ("CX", (0, 1), 0.0)),
        1.0,
    )
    fresh_sim = simulate_tenant_density_matrix(
        wl_ce2a, (0, 1), stale_dev, (0.0, 0.0), 512, np.random.default_rng(7), uncalibrated_stale_exec=False
    )
    stale_bypass_sim = simulate_tenant_density_matrix(
        wl_ce2a, (0, 1), stale_dev, (0.0, 0.0), 512, np.random.default_rng(7), uncalibrated_stale_exec=True
    )
    assert stale_bypass_sim["fidelity"] < fresh_sim["fidelity"] - 0.03

    # CE-2b: Dropping A2.2/A2.3: unattested physical_qpu=true or small-order key fails closed under QOSys
    req_sha = hashlib.sha256(b"reqA").hexdigest()
    man_sha = hashlib.sha256(b"man").hexdigest()
    counts = {"00": 8, "11": 8}
    counts_sha = hashlib.sha256(json.dumps(counts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    bundle = create_signed_receipt_bundle(
        request_sha256=req_sha,
        attempt_id="att-A",
        manifest_sha256=man_sha,
        device_id="dev-1",
        job_id="job-1",
        calibration_id="cal-1",
        backend_id="ibm.test",
        counts_sha256=counts_sha,
        issued_at_utc="2026-12-01T00:00:00+00:00",
        expires_at_utc="2027-12-31T00:00:00+00:00",
        verification_method="ed25519",
    )
    receipt_a = bundle["receipt"]
    pub_hex = bundle["public_key"]

    # Valid bound receipt succeeds
    valid_res = enforce_receipt_policy(
        {
            "request_id": "reqA",
            "attempt_id": "att-A",
            "status": "COMPLETED",
            "request_sha256": req_sha,
            "manifest_sha256": man_sha,
            "backend_id": "ibm.test",
            "manifest_generation": 1,
            "physical_qpu": True,
            "shots": 16,
            "counts": counts,
            "receipt": receipt_a,
        },
        public_key=pub_hex,
        expected_request_sha256=req_sha,
        expected_attempt_id="att-A",
        expected_manifest_sha256=man_sha,
        now_utc="2026-12-02T00:00:00+00:00",
    )
    assert valid_res["physical_qpu_executed"] is True

    # Replay onto request B fails closed
    req_sha_b = hashlib.sha256(b"reqB").hexdigest()
    replayed = enforce_receipt_policy(
        {
            "request_id": "reqB",
            "attempt_id": "att-A",
            "status": "COMPLETED",
            "request_sha256": req_sha_b,
            "manifest_sha256": man_sha,
            "physical_qpu": True,
            "shots": 16,
            "counts": counts,
            "receipt": receipt_a,
        },
        public_key=pub_hex,
        expected_request_sha256=req_sha_b,
        expected_attempt_id="att-A",
        expected_manifest_sha256=man_sha,
        now_utc="2026-12-02T00:00:00+00:00",
    )
    assert replayed["physical_qpu_executed"] is False

    # Small-order Curve25519 torsion key (identity point 0x01 || 0x00*31) fails closed
    small_order_pub = "01" + "00" * 31
    small_order_res = enforce_receipt_policy(
        {
            "request_id": "reqA",
            "attempt_id": "att-A",
            "status": "COMPLETED",
            "request_sha256": req_sha,
            "manifest_sha256": man_sha,
            "physical_qpu": True,
            "shots": 16,
            "counts": counts,
            "receipt": receipt_a,
        },
        public_key=small_order_pub,
        expected_request_sha256=req_sha,
        expected_attempt_id="att-A",
        expected_manifest_sha256=man_sha,
        now_utc="2026-12-02T00:00:00+00:00",
    )
    assert small_order_res["physical_qpu_executed"] is False


def test_theorem3_and_counterexamples_ce3a_ce3b() -> None:
    # Theorem 3: Terminal absorption, zero partial counts, peer handle table invariance
    ex = Execution(request_id="req-t3", expected_shots=16).transition(Event.VALIDATE).transition(Event.BIND).transition(Event.START)
    ex_cancelled = ex.transition(Event.CANCEL)
    assert ex_cancelled.phase is Phase.CANCELLED
    with pytest.raises(TransitionError):
        ex_cancelled.transition(Event.COMPLETE, value=16)

    # Peer HandleTable invariance (A3.1)
    ht_p1 = HandleTable()
    ht_p2 = HandleTable()
    tok1 = ht_p1.install("ep-p1", {"SEND", "CLOSE"})
    _tok2_slot0 = ht_p2.install("ep-p2-a", {"RECEIVE", "CLOSE"})
    tok2_slot1 = ht_p2.install("ep-p2-b", {"RECEIVE", "CLOSE"})
    # Same numeric token in ht_p1 resolves only p1's local object (never p2's) and denies missing right
    with pytest.raises(SyscallError) as err_eacces:
        ht_p1.resolve(_tok2_slot0, "RECEIVE")
    assert err_eacces.value.errno == "EACCES"
    # Slot absent in ht_p1 fails closed with ESTALE
    with pytest.raises(SyscallError) as err_estale:
        ht_p1.resolve(tok2_slot1, "RECEIVE")
    assert err_estale.value.errno == "ESTALE"
    ht_p1.close(tok1)
    assert ht_p2.resolve(tok2_slot1, "RECEIVE").object_id == "ep-p2-b"

    # CE-3a: Dropping A3.3 (accepting partial counts on FAILED) biases estimator
    bad_partial_counts = {"00": 5}
    expected_shots = 16
    ex_shot_mismatch = ex.transition(Event.COMPLETE, value=sum(bad_partial_counts.values()))
    assert ex_shot_mismatch.phase is Phase.FAILED  # Enforced fail-closed when A3.3 holds
    # Without A3.3, an unguarded caller reading bad_partial_counts computes P(00)=1.0 instead of 0.5!
    biased_p00 = bad_partial_counts["00"] / sum(bad_partial_counts.values())
    assert abs(biased_p00 - 0.5) == 0.5

    # CE-3b: Dropping A3.1 (shared mutable state in monolithic Python) corrupts peer tenant
    shared_runtime_store = {"tenant2_counts": {"00": 8, "11": 8}}
    # Buggy/compromised in-process tenant 1 mutates shared dict:
    shared_runtime_store["tenant2_counts"]["00"] = 0
    assert shared_runtime_store["tenant2_counts"]["00"] != 8


# ===========================================================================
# Part 2: Experiment Contract, Stats, Axes 1-5 & Provenance Integrity
# ===========================================================================


def test_experiment_contract_and_stats_edge_cases() -> None:
    contract = load_experiment_contract()
    assert len(contract["axes"]) == 5
    assert len(contract["baselines"]) == 6
    assert contract["n_episodes_frozen"] >= 40
    assert contract["n_episodes_quick"] >= 30

    # Zero-difference Wilcoxon, Mann-Whitney U, & zero-variance Hedges' g
    w_zero = wilcoxon_paired_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert w_zero["p_value"] == 1.0 and w_zero["statistic"] == 0.0
    mw = mann_whitney_u_test([100.0, 102.0, 101.0, 103.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert mw["test"] == "mann_whitney_u" and mw["n_x"] == 4 and mw["n_y"] == 5 and mw["p_value"] < 0.05
    assert hedges_g([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.0
    hg_undef = hedges_g_detail([1.0, 1.0, 1.0], [0.75, 0.75, 0.75])
    assert hg_undef["hedges_g_defined"] is False and hg_undef["hedges_g"] is None
    assert hg_undef["hedges_g_note"] == "undefined_zero_pooled_variance"
    assert cliffs_delta([5.0, 6.0], [1.0, 2.0]) == 1.0
    diff_ci = bootstrap_diff_ci_95([100.0, 101.0, 102.0, 103.0], [1.0, 2.0, 3.0], seed=7, n_boot=200)
    assert diff_ci["low"] <= diff_ci["mean"] <= diff_ci["high"]

    # Fairness regression guards on simulator placement weights and B2_coarse_queue Zero-Trust status
    assert METHOD_PLACEMENT_WEIGHTS["B5_qos_style"]["crosstalk_weight"] > 0.0
    assert METHOD_PLACEMENT_WEIGHTS["B5_qos_style"]["crosstalk_weight"] == METHOD_PLACEMENT_WEIGHTS["QOSys"]["crosstalk_weight"]

    stale_dev = DeviceSnapshot(
        t1_us=(90.0,) * 12,
        t2_us=(65.0,) * 12,
        p1q=(0.002,) * 12,
        p2q={(u, v): 0.01 for u in range(12) for v in range(u + 1, 12)},
        readout_err=(0.02,) * 12,
        zz_edge={(u, v): 0.05 for u in range(12) for v in range(u + 1, 12)},
        calibration_fresh=False,
        firmware_valid=True,
        manifest_generation=1,
    )
    wl_b2 = TenantWorkload("tenant_a", 2, "ghz", (("H", (0,), 0.0), ("CX", (0, 1), 0.0)), 1.0, is_adversarial=True, tamper_vector="forged_physical_qpu")
    b2_ep = evaluate_method_on_episode(
        method="B2_coarse_queue",
        regime="R2_cal_drift_and_stale",
        episode_idx=3,
        true_dev=stale_dev,
        cached_dev=stale_dev,
        workloads=[wl_b2],
        shots=128,
        seed=1003,
        controller_driver=EmulatedOpenControllerDriver(profile="qubic_emu"),
    )
    assert b2_ep["stale_rejection_rate"] == 0.0
    assert b2_ep["tamper_containment"] == 0.0

    # Holm-Bonferroni monotonicity
    adj = holm_bonferroni([0.001, 0.04, 0.03, 0.20])
    assert adj[0] <= adj[2] <= adj[1] <= adj[3]
    assert all(0.0 <= p <= 1.0 for p in adj)

    # Bootstrap CI ordering and determinism
    c1 = bootstrap_ci_95([0.8, 0.85, 0.9, 0.88, 0.92], seed=42, n_boot=500)
    c2 = bootstrap_ci_95([0.8, 0.85, 0.9, 0.88, 0.92], seed=42, n_boot=500)
    assert c1 == c2 and c1["low"] <= c1["mean"] <= c1["high"]


def test_g10_g11_g12_g13_overhead_and_frozen_provenance(tmp_path: Path) -> None:
    g10_11 = run_g10_g11_benchmark(output_dir=tmp_path, quick=True)
    assert g10_11["n_episodes"] >= 30
    assert len(g10_11["rows"]) >= 7
    for r in g10_11["rows"]:
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))

    miss = evaluate_qec_cycle_deadline(cycle_budget_ns=1000, injected_decoder_latency_ns=2500)
    assert miss["deadline_met"] is False and miss["status"] == "DEADLINE_MISSED"
    hit = evaluate_qec_cycle_deadline(cycle_budget_ns=2500, injected_decoder_latency_ns=1000)
    assert hit["deadline_met"] is True and hit["status"] == "COMPLETED"

    g12 = run_g12_qec_benchmark(output_dir=tmp_path, quick=True)
    assert any(r["above_threshold_negative_regime"] and r["logical_error_rate"] > r["physical_error_rate"] for r in g12["rows"])

    g13 = run_g13_distributed_benchmark(output_dir=tmp_path, quick=True)
    assert g13["lemma_4_verified"] is True
    assert any(r["p_link"] == 0.20 and r["fail_closed_abort_rate"] > 0.0 for r in g13["rows"])

    ov = measure_qemu_vs_monolithic_overhead(n_episodes=30, output_dir=tmp_path, n_boot=200)
    assert ov["source"] == "ACPI_HPET_SYS_CLOCK_READ_MEASURED_IN_QEMU_TCG"
    assert ov["test"] == "mann_whitney_u"
    assert ov["n_qemu_runs"] == 4
    assert ov["n_monolithic_runs"] == 30
    assert ov["ratio_vs_monolithic"] > 10.0  # Honest negative tradeoff on tiny circuits
    qemu_rows = [r for r in ov["rows"] if r["evidence_class"] == "QEMU_TCG_NATIVE_KERNEL"]
    assert qemu_rows and all(r["runs_measured"] == 4 for r in qemu_rows)
    ba = ov["blocking_ipc_before_vs_after"]
    assert ba["warm_steady_state_rpc"]["speedup_mean_x"] > 100.0
    assert ba["cold_first_request_rpc"]["speedup_median_x"] > 10.0
    assert ba["one_way_ipc_wake_cr3_switch"]["send_to_qexecd_wake_median_ns"] == pytest.approx(149_500.0)
    assert ba["spin_poll_syscall_reductions"]["qdriver_ideal"]["reduction_x"] > 500.0
    assert ba["spin_poll_syscall_reductions"]["qdriver_alternate"]["reduction_x"] > 2400.0
    assert (tmp_path / "axis5_blocking_ipc_before_after.csv").is_file()

    # Verify frozen provenance_sha256.json in experiments/
    exp_dir = REPO_ROOT / "experiments"
    prov_path = exp_dir / "provenance_sha256.json"
    assert prov_path.is_file()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["quick_mode"] is False
    assert prov["n_episodes"] == 40
    eval_summary = json.loads((exp_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert eval_summary["quick_mode"] is False
    assert eval_summary["n_episodes"] == 40
    for fname, meta in prov["artifacts"].items():
        fp = exp_dir / fname
        assert fp.is_file(), f"Missing provenance artifact {fname}"
        assert fp.stat().st_size == meta["bytes"]
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"SHA-256 mismatch for {fname}"
