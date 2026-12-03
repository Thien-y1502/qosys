"""Tests for G12 real Stim + PyMatching rotated surface code QEC evaluation (Python 3.12)."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest

import qosys_eval.g12 as g12_mod
from qosys_eval.g12 import (
    compute_mechanistic_idle_rounds,
    depolarizing_semigroup_idle_error,
    evaluate_qec_cycle_deadline,
    run_g12_qec_benchmark,
    simulate_rotated_surface_code,
)


def test_no_synthetic_phenomenological_constants_remain() -> None:
    """Verify fake phenomenological formula constants and hardcoded backlog jumps were completely removed."""
    for removed_symbol in (
        "SURFACE_CODE_P_TH",
        "SURFACE_CODE_PREFACTOR",
        "UNGUARDED_DEADLINE_BACKLOG_ERROR",
        "_surface_code_logical_error_rate",
    ):
        assert not hasattr(g12_mod, removed_symbol), f"Legacy synthetic symbol {removed_symbol!r} still present"


def test_fail_closed_runtime_error_when_stim_or_pymatching_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail-closed integrity: missing stim or pymatching must raise explicit RuntimeError, never fall back."""
    monkeypatch.setitem(sys.modules, "pymatching", None)
    with pytest.raises(RuntimeError, match="pymatching"):
        simulate_rotated_surface_code(code_distance=3, physical_error_rate=0.005, n_shots=64, seed=1)
    with pytest.raises(RuntimeError, match="pymatching"):
        evaluate_qec_cycle_deadline(
            cycle_budget_ns=10_000,
            injected_decoder_latency_ns=5_000,
            code_distance=3,
            physical_error_rate=0.005,
            code_family="surface",
        )
    with pytest.raises(RuntimeError, match="pymatching"):
        run_g12_qec_benchmark(quick=True)


def test_real_stim_pymatching_threshold_scaling_and_wall_clock_latency() -> None:
    """Verify below-threshold suppression, above-threshold degradation, determinism, and real CPU timings."""
    # Determinism check
    sim_a = simulate_rotated_surface_code(code_distance=3, physical_error_rate=0.005, n_shots=2048, seed=777)
    sim_b = simulate_rotated_surface_code(code_distance=3, physical_error_rate=0.005, n_shots=2048, seed=777)
    assert sim_a["logical_errors"] == sim_b["logical_errors"]
    assert sim_a["logical_error_rate"] == sim_b["logical_error_rate"]
    assert sim_a["decoder_engine"] == "stim_pymatching_mwpm"
    assert sim_a["physical_qubits"] == 17
    assert sim_a["batch_decode_ns_per_shot"] > 0.0
    assert sim_a["single_shot_decode_ns_median"] > 0.0

    # Below-threshold suppression at p = 0.003 with 32,768 shots: LER(d=7) < LER(d=5) < LER(d=3)
    below = {
        d: simulate_rotated_surface_code(code_distance=d, physical_error_rate=0.003, n_shots=32768, seed=101 + d)
        for d in (3, 5, 7)
    }
    assert below[7]["logical_error_rate"] < below[5]["logical_error_rate"] < below[3]["logical_error_rate"]
    # Real CPU decoding latency scales up with distance (d=7 batch latency > d=3 batch latency)
    assert below[7]["batch_decode_ns_per_shot"] > below[3]["batch_decode_ns_per_shot"]

    # Above-threshold degradation at p = 0.015: LER(d=7) > LER(d=5) > LER(d=3) > p_phys
    above = {
        d: simulate_rotated_surface_code(code_distance=d, physical_error_rate=0.015, n_shots=4096, seed=202 + d)
        for d in (3, 5, 7)
    }
    assert above[7]["logical_error_rate"] > above[5]["logical_error_rate"] > above[3]["logical_error_rate"] > 0.015


def test_mechanistic_backlog_idle_rounds_increase_stim_logical_error_rate() -> None:
    """Verify mechanistic Stim backlog simulation (no hardcoded +0.14): extra idle rounds raise LER."""
    assert depolarizing_semigroup_idle_error(0.005, 0, 5) == 0.0
    assert 0.0 < depolarizing_semigroup_idle_error(0.005, 5, 5) < 0.01
    assert compute_mechanistic_idle_rounds(service_time_ns=5_000, cycle_deadline_ns=10_000, code_distance=5) == 0
    assert compute_mechanistic_idle_rounds(service_time_ns=14_500, cycle_deadline_ns=10_000, code_distance=5) == 5

    base = simulate_rotated_surface_code(
        code_distance=5, physical_error_rate=0.005, n_shots=4096, seed=55, idle_rounds_added=0
    )
    backlog_4 = simulate_rotated_surface_code(
        code_distance=5, physical_error_rate=0.005, n_shots=4096, seed=55, idle_rounds_added=4
    )
    backlog_10 = simulate_rotated_surface_code(
        code_distance=5, physical_error_rate=0.005, n_shots=4096, seed=55, idle_rounds_added=10
    )
    assert backlog_4["rounds"] == 9
    assert backlog_10["rounds"] == 15
    assert base["logical_error_rate"] < backlog_4["logical_error_rate"] < backlog_10["logical_error_rate"]


def test_evaluate_qec_cycle_deadline_surface_and_repetition() -> None:
    """Verify fail-closed deadline evaluation API for both real surface code and analytical repetition code."""
    surf_ok = evaluate_qec_cycle_deadline(
        cycle_budget_ns=50_000,
        injected_decoder_latency_ns=5_000,
        code_distance=3,
        physical_error_rate=0.005,
        code_family="surface",
    )
    assert surf_ok["deadline_met"] is True
    assert surf_ok["status"] == "COMPLETED"
    assert surf_ok["idle_rounds_added"] == 0
    assert surf_ok["decoder_engine"] == "stim_pymatching_mwpm"
    assert surf_ok["measured_cpu_decoder_latency_ns"] is not None and surf_ok["measured_cpu_decoder_latency_ns"] > 0

    surf_miss = evaluate_qec_cycle_deadline(
        cycle_budget_ns=2_000,
        injected_decoder_latency_ns=9_000,
        code_distance=5,
        physical_error_rate=0.005,
        code_family="surface",
    )
    assert surf_miss["deadline_met"] is False
    assert surf_miss["status"] == "DEADLINE_MISSED"
    assert surf_miss["idle_rounds_added"] > 0

    rep = evaluate_qec_cycle_deadline(
        cycle_budget_ns=2_000,
        injected_decoder_latency_ns=1_000,
        code_distance=3,
        physical_error_rate=0.01,
        code_family="repetition",
    )
    expected_rep = 3 * (0.01 ** 2) * 0.99 + (0.01 ** 3)
    assert math.isclose(rep["logical_error_rate"], expected_rep, rel_tol=0.0, abs_tol=1e-12)


def test_run_g12_qec_benchmark_end_to_end_and_csv_schema(tmp_path: Path) -> None:
    """Run full quick G12 benchmark with Stim+PyMatching and verify schema, stats, sweep, and CSV output."""
    res = run_g12_qec_benchmark(output_dir=tmp_path, quick=True)
    assert res["decoder_engine"] == "stim_pymatching_mwpm"
    assert res["evidence_class"] == "NOISE_MODEL_SIMULATION"
    assert len(res["rows"]) == 15  # 3 distances x 5 physical error rates
    assert len(res["paired_tests"]) == 15
    assert len(res["deadline_sweep"]) == 5

    # Verify below-threshold suppression at p=0.003 across distances 3 -> 5 -> 7
    p003 = {r["code_distance"]: r["logical_error_rate"] for r in res["rows"] if r["physical_error_rate"] == 0.003}
    assert p003[7] < p003[5] < p003[3]

    # Verify above-threshold negative regime at p=0.015
    above_rows = [r for r in res["rows"] if r["above_threshold_negative_regime"]]
    assert len(above_rows) == 3
    assert all(r["logical_error_rate"] > r["physical_error_rate"] for r in above_rows)

    # Verify deadline sweep spans both missed (2 us -> idle_rounds > 0) and met (50 us -> idle_rounds == 0)
    sw_by_ns = {s["cycle_deadline_ns"]: s for s in res["deadline_sweep"]}
    assert sw_by_ns[50_000]["deadline_met"] is True
    assert sw_by_ns[50_000]["idle_rounds_added"] == 0
    assert sw_by_ns[50_000]["unguarded_backlog_logical_error_rate"] == sw_by_ns[50_000]["logical_error_rate"]
    if not sw_by_ns[2_000]["deadline_met"]:
        assert sw_by_ns[2_000]["idle_rounds_added"] >= 1
        assert sw_by_ns[2_000]["unguarded_backlog_logical_error_rate"] >= sw_by_ns[2_000]["logical_error_rate"]

    # Verify CSV output integrity
    csv_path = tmp_path / "axis3_g12_qec_deadlines.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 15
    assert all(r["decoder_engine"] == "stim_pymatching_mwpm" for r in csv_rows)
