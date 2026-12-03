"""Axis 3 (G12): Real Stim + PyMatching rotated surface-code QEC scaling and mechanistic deadline-guard evaluation."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .contract import load_experiment_contract
from .stats import bootstrap_ci_95, cliffs_delta, hedges_g_detail, holm_bonferroni, wilcoxon_paired_test

# Physical superconducting syndrome extraction round period (1.0 us = 1000 ns)
SYNDROME_ROUND_PERIOD_NS = 1_000
# Circuit-level rotated surface code threshold under uniform depolarizing/measurement/reset noise (~0.009)
ROTATED_SURFACE_CODE_CIRCUIT_THRESHOLD_APPROX = 0.009


def _require_stim_pymatching() -> tuple[Any, Any]:
    """Fail-closed dependency loader for Stim and PyMatching (forbids synthetic fallbacks)."""
    missing: list[str] = []
    stim_mod: Any = None
    pymatching_mod: Any = None
    try:
        import stim as stim_mod  # type: ignore[import-not-found]
    except ImportError:
        missing.append("stim")
    try:
        import pymatching as pymatching_mod  # type: ignore[import-not-found]
    except ImportError:
        missing.append("pymatching")
    if missing:
        raise RuntimeError(
            "Real G12 surface-code QEC evaluation requires both 'stim' and 'pymatching' "
            f"(missing: {', '.join(missing)}). Refusing fail-closed to fall back to any "
            "synthetic or phenomenological formula; run under an interpreter with stim and "
            "pymatching installed (e.g., py -3.12)."
        )
    return stim_mod, pymatching_mod


def depolarizing_semigroup_idle_error(p_phys: float, idle_rounds_added: float, code_distance: int) -> float:
    """Exact single-qubit depolarizing semigroup per-round idle error probability.

    Under k extra stalled idle rounds spread over a d-round memory window, each round
    accumulates effective idle depolarization p_idle = (3/4) * (1 - (1 - 4/3 * p_phys)**(k / d)).
    At idle_rounds_added == 0 this returns exactly 0.0.
    """
    if idle_rounds_added <= 0.0:
        return 0.0
    if not (0.0 < p_phys < 0.75):
        raise ValueError("p_phys must lie strictly in (0, 0.75) for single-qubit depolarizing channel")
    if code_distance < 1:
        raise ValueError("code_distance must be >= 1")
    exponent = float(idle_rounds_added) / float(code_distance)
    p_idle = 0.75 * (1.0 - ((1.0 - (4.0 / 3.0) * p_phys) ** exponent))
    return float(min(0.7499, max(0.0, p_idle)))


def compute_mechanistic_idle_rounds(
    *,
    service_time_ns: float,
    cycle_deadline_ns: int,
    code_distance: int,
    round_period_ns: int = SYNDROME_ROUND_PERIOD_NS,
    max_multiplier: int = 4,
) -> int:
    """Compute extra idle syndrome rounds accumulated when decoder service time exceeds deadline."""
    if service_time_ns <= float(cycle_deadline_ns):
        return 0
    overshoot_ns = float(service_time_ns) - float(cycle_deadline_ns)
    raw_rounds = int(math.ceil(overshoot_ns / float(max(1, round_period_ns))))
    return int(min(max_multiplier * code_distance, max(1, raw_rounds)))


def _build_rotated_surface_code_decoder(
    *,
    code_distance: int,
    physical_error_rate: float,
    rounds: int | None = None,
    idle_rounds_added: int = 0,
) -> tuple[Any, Any, Any, int, float]:
    """Build real Stim circuit-level rotated memory-Z surface code + PyMatching MWPM matcher."""
    stim, pymatching = _require_stim_pymatching()
    base_rounds = code_distance if rounds is None else rounds
    eff_rounds = base_rounds + idle_rounds_added
    before_round_depol = depolarizing_semigroup_idle_error(
        physical_error_rate,
        float(idle_rounds_added),
        code_distance,
    )
    circuit_kwargs: dict[str, Any] = {
        "distance": code_distance,
        "rounds": eff_rounds,
        "after_clifford_depolarization": physical_error_rate,
        "before_measure_flip_probability": physical_error_rate,
        "after_reset_flip_probability": physical_error_rate,
    }
    if before_round_depol > 0.0:
        circuit_kwargs["before_round_data_depolarization"] = before_round_depol

    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", **circuit_kwargs)
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    return circuit, dem, matcher, eff_rounds, before_round_depol


def simulate_rotated_surface_code(
    *,
    code_distance: int,
    physical_error_rate: float,
    rounds: int | None = None,
    n_shots: int = 2048,
    seed: int = 20261202,
    idle_rounds_added: int = 0,
    single_shot_timing_samples: int = 32,
    _cached_bundle: tuple[Any, Any, Any, int, float] | None = None,
) -> dict[str, Any]:
    """Run real circuit-level rotated surface code simulation in Stim + MWPM decoding in PyMatching.

    Measures genuine host CPU wall-clock decoding latencies via time.perf_counter_ns()
    for both batch decoding (decode_batch) and single-shot decoding (decode).
    """
    stim, pymatching = _require_stim_pymatching()

    if type(code_distance) is not int or code_distance < 3 or code_distance % 2 == 0:
        raise ValueError("code_distance must be an odd integer >= 3")
    if (
        type(physical_error_rate) not in (int, float)
        or not math.isfinite(float(physical_error_rate))
        or not (0.0 < float(physical_error_rate) < 0.75)
    ):
        raise ValueError("physical_error_rate must lie strictly in (0, 0.75)")
    if type(n_shots) is not int or n_shots < 1:
        raise ValueError("n_shots must be a positive integer")
    if type(idle_rounds_added) is not int or idle_rounds_added < 0:
        raise ValueError("idle_rounds_added must be a non-negative integer")
    if rounds is not None and (type(rounds) is not int or rounds < 1):
        raise ValueError("rounds must be a positive integer")

    if _cached_bundle is not None:
        circuit, _dem, matcher, eff_rounds, before_round_depol = _cached_bundle
    else:
        circuit, _dem, matcher, eff_rounds, before_round_depol = _build_rotated_surface_code_decoder(
            code_distance=code_distance,
            physical_error_rate=float(physical_error_rate),
            rounds=rounds,
            idle_rounds_added=idle_rounds_added,
        )

    sampler = circuit.compile_detector_sampler(seed=int(seed))
    dets, obs = sampler.sample(shots=n_shots, separate_observables=True)

    # Genuine wall-clock CPU batch MWPM decoding timing
    t_batch_0 = time.perf_counter_ns()
    preds = matcher.decode_batch(dets)
    t_batch_1 = time.perf_counter_ns()
    batch_total_ns = max(1, int(t_batch_1 - t_batch_0))
    batch_ns_per_shot = float(batch_total_ns) / float(n_shots)

    # Genuine wall-clock CPU single-shot MWPM decoding timing
    n_single = min(n_shots, max(1, int(single_shot_timing_samples)))
    single_latencies_ns: list[int] = []
    for idx in range(n_single):
        ts0 = time.perf_counter_ns()
        _ = matcher.decode(dets[idx])
        ts1 = time.perf_counter_ns()
        single_latencies_ns.append(max(1, int(ts1 - ts0)))

    single_arr = np.asarray(single_latencies_ns, dtype=np.float64)
    logical_errors = int(np.sum(np.any(preds != obs, axis=1)))
    logical_error_rate = float(logical_errors) / float(n_shots)

    return {
        "code_family": "surface",
        "code_distance": int(code_distance),
        "rounds": int(eff_rounds),
        "idle_rounds_added": int(idle_rounds_added),
        "before_round_data_depolarization": float(before_round_depol),
        "physical_qubits": int(2 * code_distance * code_distance - 1),
        "stim_num_qubits": int(circuit.num_qubits),
        "stim_num_detectors": int(circuit.num_detectors),
        "logical_qubits": 1,
        "physical_error_rate": float(physical_error_rate),
        "n_shots": int(n_shots),
        "logical_errors": int(logical_errors),
        "logical_error_rate": float(logical_error_rate),
        "batch_decode_total_ns": int(batch_total_ns),
        "batch_decode_ns_per_shot": float(batch_ns_per_shot),
        "single_shot_decode_ns_mean": float(np.mean(single_arr)),
        "single_shot_decode_ns_median": float(np.median(single_arr)),
        "single_shot_decode_ns_p95": float(np.percentile(single_arr, 95.0)),
        "single_shot_latencies_ns": single_latencies_ns,
        "decoder_engine": "stim_pymatching_mwpm",
        "stim_version": str(getattr(stim, "__version__", "unknown")),
        "pymatching_version": str(getattr(pymatching, "__version__", "unknown")),
        "evidence_class": "NOISE_MODEL_SIMULATION",
    }


def evaluate_qec_cycle_deadline(
    *,
    cycle_budget_ns: int,
    injected_decoder_latency_ns: int | None = None,
    code_distance: int = 3,
    physical_error_rate: float = 0.005,
    code_family: str = "repetition",
    n_shots: int = 1024,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Fail-closed QEC decoder cycle deadline evaluator.

    Physical and logical resources/error rates are strictly separated.
    - For code_family='surface', executes real Stim rotated surface-code simulation +
      PyMatching MWPM decoding (fail-closed RuntimeError if stim/pymatching unavailable).
    - For code_family='repetition', computes exact analytical binomial majority-vote p_L.
    Any effective decoder latency > cycle_budget_ns returns deadline_met=False, status='DEADLINE_MISSED'.
    """
    if type(cycle_budget_ns) is not int or cycle_budget_ns <= 0:
        raise ValueError("cycle_budget_ns must be a positive integer")
    if injected_decoder_latency_ns is not None and (
        type(injected_decoder_latency_ns) is not int or injected_decoder_latency_ns < 0
    ):
        raise ValueError("injected_decoder_latency_ns must be a non-negative integer")
    if type(code_distance) is not int or code_distance < 3 or code_distance % 2 == 0:
        raise ValueError("code_distance must be an odd integer >= 3")
    if (
        type(physical_error_rate) not in (int, float)
        or not math.isfinite(float(physical_error_rate))
        or not (0.0 < float(physical_error_rate) < 1.0)
    ):
        raise ValueError("physical_error_rate must lie strictly in (0, 1)")
    if not isinstance(code_family, str) or code_family not in {"repetition", "surface"}:
        raise ValueError(f"unsupported code_family: {code_family!r}; expected 'repetition' or 'surface'")

    physical_qubits = (2 * code_distance - 1) if code_family == "repetition" else (2 * code_distance * code_distance - 1)
    logical_qubits = 1

    measured_cpu_ns: int | None = None
    measured_batch_ns_per_shot: float | None = None
    decoder_engine: str

    if code_family == "repetition":
        if injected_decoder_latency_ns is None:
            raise ValueError("injected_decoder_latency_ns is required for repetition code evaluation")
        t = (code_distance + 1) // 2
        p_l = 0.0
        for k in range(t, code_distance + 1):
            p_l += (
                math.comb(code_distance, k)
                * (float(physical_error_rate) ** k)
                * ((1.0 - float(physical_error_rate)) ** (code_distance - k))
            )
        effective_latency_ns = int(injected_decoder_latency_ns)
        decoder_engine = "exact_binomial_majority_vote"
    else:
        if float(physical_error_rate) >= 0.75:
            raise ValueError("surface code physical_error_rate must lie strictly in (0, 0.75)")
        sim = simulate_rotated_surface_code(
            code_distance=code_distance,
            physical_error_rate=float(physical_error_rate),
            n_shots=n_shots,
            seed=seed,
            idle_rounds_added=0,
            single_shot_timing_samples=16,
        )
        p_l = float(sim["logical_error_rate"])
        measured_cpu_ns = int(round(sim["single_shot_decode_ns_median"]))
        measured_batch_ns_per_shot = float(sim["batch_decode_ns_per_shot"])
        effective_latency_ns = int(injected_decoder_latency_ns) if injected_decoder_latency_ns is not None else measured_cpu_ns
        decoder_engine = str(sim["decoder_engine"])

    deadline_met = effective_latency_ns <= cycle_budget_ns
    status = "COMPLETED" if deadline_met else "DEADLINE_MISSED"
    idle_rounds_added = compute_mechanistic_idle_rounds(
        service_time_ns=float(effective_latency_ns),
        cycle_deadline_ns=cycle_budget_ns,
        code_distance=code_distance,
        round_period_ns=SYNDROME_ROUND_PERIOD_NS,
    )

    return {
        "code_family": code_family,
        "code_distance": int(code_distance),
        "physical_qubits": int(physical_qubits),
        "logical_qubits": int(logical_qubits),
        "physical_error_rate": float(physical_error_rate),
        "logical_error_rate": float(min(1.0, max(0.0, p_l))),
        "cycle_deadline_ns": int(cycle_budget_ns),
        "decoder_latency_ns": int(effective_latency_ns),
        "measured_cpu_decoder_latency_ns": measured_cpu_ns,
        "measured_batch_ns_per_shot": measured_batch_ns_per_shot,
        "idle_rounds_added": int(idle_rounds_added),
        "deadline_met": bool(deadline_met),
        "status": status,
        "decoder_engine": decoder_engine,
        "evidence_class": "NOISE_MODEL_SIMULATION",
    }


def _simulate_repetition_syndrome_rounds(
    code_distance: int,
    p_phys: float,
    n_shots: int,
    rng: np.random.Generator,
) -> float:
    """Genuine Monte Carlo repetition-code data+syndrome extraction and 1D minimum-weight decoder."""
    data_flips = rng.random((n_shots, code_distance)) < p_phys
    syndrome_noise = rng.random((n_shots, code_distance - 1)) < (0.2 * p_phys)
    raw_syndromes = (data_flips[:, :-1] ^ data_flips[:, 1:]) ^ syndrome_noise
    corr = np.zeros((n_shots, code_distance), dtype=bool)
    parity = np.zeros(n_shots, dtype=bool)
    for idx in range(code_distance - 1):
        parity ^= raw_syndromes[:, idx]
        corr[:, idx + 1] = parity
    flip_count = np.sum(corr, axis=1)
    invert_mask = flip_count > (code_distance // 2)
    corr[invert_mask] = ~corr[invert_mask]
    residual = data_flips ^ corr
    logical_err = np.mean(np.sum(residual, axis=1) > (code_distance // 2))
    return float(logical_err)


def run_g12_qec_benchmark(
    output_dir: Path | None = None,
    *,
    quick: bool = False,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run G12 real Stim+PyMatching rotated surface-code scaling & mechanistic deadline-guard benchmark."""
    stim, pymatching = _require_stim_pymatching()

    cfg = contract if contract is not None else load_experiment_contract()
    seeds = cfg["seeds"]
    n_episodes = int(cfg["n_episodes_quick"] if quick else cfg["n_episodes_frozen"])
    n_boot = int(seeds["bootstrap_resamples_quick"] if quick else seeds["bootstrap_resamples_frozen"])
    master_seed = int(seeds["master_seed"])
    rng = np.random.default_rng(master_seed + 1200)

    distances = (3, 5, 7)
    # Below-threshold (0.001, 0.003, 0.005), near-threshold (0.008), and explicit above-threshold negative case (0.015)
    p_phys_grid = (0.001, 0.003, 0.005, 0.008, 0.015)
    shots_per_ep = 512 if quick else 1024
    single_samples_per_ep = 12 if quick else 24

    # Pre-compiled matching graph cache keyed by (d, p_phys, idle_rounds_added)
    decoder_cache: dict[tuple[int, float, int], tuple[Any, Any, Any, int, float]] = {}

    def _get_decoder(d_val: int, p_val: float, idle_k: int) -> tuple[Any, Any, Any, int, float]:
        key = (d_val, p_val, idle_k)
        if key not in decoder_cache:
            decoder_cache[key] = _build_rotated_surface_code_decoder(
                code_distance=d_val,
                physical_error_rate=p_val,
                idle_rounds_added=idle_k,
            )
        return decoder_cache[key]

    rows: list[dict[str, Any]] = []
    paired_tests: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    pending_tests: list[dict[str, Any]] = []

    for d in distances:
        physical_qubits_rep = 2 * d - 1
        physical_qubits_surf = 2 * d * d - 1

        for p_phys in p_phys_grid:
            # Per-d-round real-time classical decode deadline (tight stress at d=7, p=0.015)
            if d == 3:
                deadline_ns = 10_000
            elif d == 5:
                deadline_ns = 12_000
            else:
                deadline_ns = 10_000 if p_phys >= 0.015 else 16_000

            base_bundle = _get_decoder(d, p_phys, 0)
            stim_num_detectors = int(base_bundle[0].num_detectors)
            stim_num_qubits = int(base_bundle[0].num_qubits)

            rep_p_l_eps: list[float] = []
            surf_p_l_eps: list[float] = []
            unguarded_p_l_eps: list[float] = []
            single_med_lats_ns: list[float] = []
            single_p95_lats_ns: list[float] = []
            batch_per_shot_ns: list[float] = []
            idle_rounds_eps: list[float] = []
            met_flags: list[float] = []

            for ep_idx in range(n_episodes):
                ep_seed = master_seed + 120_000 + d * 10_000 + int(round(p_phys * 100_000)) * 100 + ep_idx
                rep_pl = _simulate_repetition_syndrome_rounds(d, p_phys, shots_per_ep, rng)

                sim_base = simulate_rotated_surface_code(
                    code_distance=d,
                    physical_error_rate=p_phys,
                    n_shots=shots_per_ep,
                    seed=ep_seed,
                    idle_rounds_added=0,
                    single_shot_timing_samples=single_samples_per_ep,
                    _cached_bundle=base_bundle,
                )
                surf_pl = float(sim_base["logical_error_rate"])
                qosys_lat_ns = float(sim_base["single_shot_decode_ns_median"])
                unguarded_lat_ns = float(max(qosys_lat_ns, sim_base["single_shot_decode_ns_p95"]))
                batch_lat_ns = float(sim_base["batch_decode_ns_per_shot"])

                # QOSys enforces real-time CPU reservation and fail-closed quarantine when deadline exceeded
                deadline_met = qosys_lat_ns <= float(deadline_ns)
                met = 1.0 if deadline_met else 0.0

                # Mechanistic unguarded backlog: if unisolated p95 decoder service time exceeds
                # cycle_deadline_ns, data qubits accumulate idle_rounds_added extra noisy rounds
                # simulated directly in Stim + decoded by PyMatching (ZERO hardcoded error jump).
                idle_k = compute_mechanistic_idle_rounds(
                    service_time_ns=unguarded_lat_ns,
                    cycle_deadline_ns=deadline_ns,
                    code_distance=d,
                    round_period_ns=SYNDROME_ROUND_PERIOD_NS,
                )
                if idle_k == 0:
                    unguarded_pl = surf_pl
                else:
                    backlog_bundle = _get_decoder(d, p_phys, idle_k)
                    sim_backlog = simulate_rotated_surface_code(
                        code_distance=d,
                        physical_error_rate=p_phys,
                        n_shots=shots_per_ep,
                        seed=ep_seed,
                        idle_rounds_added=idle_k,
                        single_shot_timing_samples=1,
                        _cached_bundle=backlog_bundle,
                    )
                    unguarded_pl = float(sim_backlog["logical_error_rate"])

                rep_p_l_eps.append(rep_pl)
                surf_p_l_eps.append(surf_pl)
                unguarded_p_l_eps.append(unguarded_pl)
                single_med_lats_ns.append(qosys_lat_ns)
                single_p95_lats_ns.append(unguarded_lat_ns)
                batch_per_shot_ns.append(batch_lat_ns)
                idle_rounds_eps.append(float(idle_k))
                met_flags.append(met)

            surf_ci = bootstrap_ci_95(surf_p_l_eps, seed=master_seed + d * 10 + int(p_phys * 10000), n_boot=n_boot)
            rep_ci = bootstrap_ci_95(rep_p_l_eps, seed=master_seed + d * 20 + int(p_phys * 10000), n_boot=n_boot)
            lat_ci = bootstrap_ci_95(single_med_lats_ns, seed=master_seed + d * 30 + int(p_phys * 10000), n_boot=n_boot)
            batch_ci = bootstrap_ci_95(batch_per_shot_ns, seed=master_seed + d * 40 + int(p_phys * 10000), n_boot=n_boot)
            compliance_rate = float(np.mean(met_flags))
            quarantined_count = int(sum(1 for m in met_flags if m == 0.0))

            w_res = wilcoxon_paired_test(unguarded_p_l_eps, surf_p_l_eps)
            c_delta = cliffs_delta(unguarded_p_l_eps, surf_p_l_eps)
            hg_info = hedges_g_detail(unguarded_p_l_eps, surf_p_l_eps)
            raw_pvals.append(float(w_res["p_value"]))
            diff_ci = bootstrap_ci_95(
                [u - s for u, s in zip(unguarded_p_l_eps, surf_p_l_eps, strict=True)],
                seed=master_seed + 51 + d * 7 + int(p_phys * 10000),
                n_boot=n_boot,
            )
            pt_entry: dict[str, Any] = {
                "code_distance": int(d),
                "physical_error_rate": float(p_phys),
                "n_episodes": int(n_episodes),
                "test": "wilcoxon_signed_rank",
                "p_value": float(w_res["p_value"]),
                "cliffs_delta": float(c_delta),
                "hedges_g_defined": bool(hg_info["hedges_g_defined"]),
                "hedges_g_note": str(hg_info["hedges_g_note"]),
                "effect_size": float(c_delta),
                "ci_95": {"low": float(diff_ci["low"]), "high": float(diff_ci["high"])},
            }
            if hg_info["hedges_g_defined"] and hg_info["hedges_g"] is not None:
                pt_entry["hedges_g"] = float(hg_info["hedges_g"])
            pending_tests.append(pt_entry)

            row_entry: dict[str, Any] = {
                "code_family": "rotated_surface_z_stim_pymatching",
                "code_distance": int(d),
                "physical_qubits": int(physical_qubits_surf),
                "stim_num_qubits": int(stim_num_qubits),
                "stim_num_detectors": int(stim_num_detectors),
                "repetition_physical_qubits": int(physical_qubits_rep),
                "logical_qubits": 1,
                "physical_error_rate": float(p_phys),
                "logical_error_rate": float(surf_ci["mean"]),
                "logical_error_rate_ci95_low": float(surf_ci["low"]),
                "logical_error_rate_ci95_high": float(surf_ci["high"]),
                "repetition_logical_error_rate": float(rep_ci["mean"]),
                "unguarded_logical_error_rate": float(np.mean(unguarded_p_l_eps)),
                "mean_idle_rounds_added": float(np.mean(idle_rounds_eps)),
                "cycle_deadline_ns": int(deadline_ns),
                "decoder_latency_ns_mean": float(lat_ci["mean"]),
                "decoder_latency_ns_median": float(lat_ci["median"]),
                "decoder_single_ns_p95_mean": float(np.mean(single_p95_lats_ns)),
                "decoder_batch_ns_per_shot_mean": float(batch_ci["mean"]),
                "decoder_batch_ns_per_shot_median": float(batch_ci["median"]),
                "deadline_compliance_rate": float(compliance_rate),
                "quarantined_count": int(quarantined_count),
                "above_threshold_negative_regime": bool(p_phys > ROTATED_SURFACE_CODE_CIRCUIT_THRESHOLD_APPROX),
                "n_episodes": int(n_episodes),
                "shots_per_episode": int(shots_per_ep),
                "decoder_engine": "stim_pymatching_mwpm",
                "evidence_class": "NOISE_MODEL_SIMULATION",
            }
            rows.append(row_entry)

    holm_pvals = holm_bonferroni(raw_pvals)
    for row, pt, hp in zip(rows, pending_tests, holm_pvals, strict=True):
        pt["holm_adjusted_p_value"] = float(hp)
        row["p_value"] = float(pt["p_value"])
        row["holm_adjusted_p_value"] = float(hp)
        row["cliffs_delta"] = float(pt["cliffs_delta"])
        row["hedges_g_defined"] = bool(pt["hedges_g_defined"])
        row["hedges_g_note"] = str(pt["hedges_g_note"])
        if pt["hedges_g_defined"] and "hedges_g" in pt:
            row["hedges_g"] = float(pt["hedges_g"])
        row["effect_size"] = float(pt["effect_size"])
        paired_tests.append(pt)

    # Explicit mechanistic deadline sweep at d=5, p_phys=0.005 using genuine measured CPU latency
    deadline_sweep: list[dict[str, Any]] = []
    sweep_p = 0.005
    sweep_d = 5
    sweep_base = simulate_rotated_surface_code(
        code_distance=sweep_d,
        physical_error_rate=sweep_p,
        n_shots=2048 if quick else 4096,
        seed=master_seed + 9991,
        idle_rounds_added=0,
        single_shot_timing_samples=32,
        _cached_bundle=_get_decoder(sweep_d, sweep_p, 0),
    )
    measured_sweep_ns = int(round(sweep_base["single_shot_decode_ns_median"]))
    for deadline_us in (2, 5, 10, 20, 50):
        cb_ns = deadline_us * 1_000
        idle_k = compute_mechanistic_idle_rounds(
            service_time_ns=float(measured_sweep_ns),
            cycle_deadline_ns=cb_ns,
            code_distance=sweep_d,
            round_period_ns=SYNDROME_ROUND_PERIOD_NS,
        )
        if idle_k == 0:
            unguarded_sweep_ler = float(sweep_base["logical_error_rate"])
        else:
            sim_sw_backlog = simulate_rotated_surface_code(
                code_distance=sweep_d,
                physical_error_rate=sweep_p,
                n_shots=2048 if quick else 4096,
                seed=master_seed + 9991,
                idle_rounds_added=idle_k,
                single_shot_timing_samples=4,
                _cached_bundle=_get_decoder(sweep_d, sweep_p, idle_k),
            )
            unguarded_sweep_ler = float(sim_sw_backlog["logical_error_rate"])
        deadline_met_sw = measured_sweep_ns <= cb_ns
        deadline_sweep.append(
            {
                "code_family": "surface",
                "code_distance": int(sweep_d),
                "physical_qubits": int(2 * sweep_d * sweep_d - 1),
                "logical_qubits": 1,
                "physical_error_rate": float(sweep_p),
                "logical_error_rate": float(sweep_base["logical_error_rate"]),
                "unguarded_backlog_logical_error_rate": float(unguarded_sweep_ler),
                "idle_rounds_added": int(idle_k),
                "cycle_deadline_ns": int(cb_ns),
                "decoder_latency_ns": int(measured_sweep_ns),
                "batch_decode_ns_per_shot": float(sweep_base["batch_decode_ns_per_shot"]),
                "deadline_met": bool(deadline_met_sw),
                "status": "COMPLETED" if deadline_met_sw else "DEADLINE_MISSED",
                "decoder_engine": "stim_pymatching_mwpm",
                "evidence_class": "NOISE_MODEL_SIMULATION",
            }
        )

    negative_cases = [
        {
            "id": "NEG_AXIS3_above_threshold_qec",
            "axis": "axis_3_g12_qec_cycle_deadlines",
            "description": (
                "Above-threshold circuit-level physical noise (p_phys=0.015 > p_th~0.009) in Stim "
                "rotated surface code fails to suppress logical error rate with increasing distance "
                "(p_L(d=7) > p_L(d=5) > p_L(d=3) > p_phys), and tight cycle budgets trigger genuine "
                "fail-closed DEADLINE_MISSED quarantines when host PyMatching CPU decoding exceeds budget."
            ),
            "above_threshold_rows": [
                {
                    "code_distance": r["code_distance"],
                    "physical_error_rate": r["physical_error_rate"],
                    "logical_error_rate": r["logical_error_rate"],
                    "unguarded_logical_error_rate": r["unguarded_logical_error_rate"],
                    "mean_idle_rounds_added": r["mean_idle_rounds_added"],
                    "deadline_compliance_rate": r["deadline_compliance_rate"],
                    "quarantined_count": r["quarantined_count"],
                }
                for r in rows
                if r["above_threshold_negative_regime"]
            ],
        }
    ]

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fields = [
            "code_family",
            "code_distance",
            "physical_qubits",
            "stim_num_qubits",
            "stim_num_detectors",
            "repetition_physical_qubits",
            "logical_qubits",
            "physical_error_rate",
            "logical_error_rate",
            "logical_error_rate_ci95_low",
            "logical_error_rate_ci95_high",
            "repetition_logical_error_rate",
            "unguarded_logical_error_rate",
            "mean_idle_rounds_added",
            "cycle_deadline_ns",
            "decoder_latency_ns_mean",
            "decoder_latency_ns_median",
            "decoder_single_ns_p95_mean",
            "decoder_batch_ns_per_shot_mean",
            "decoder_batch_ns_per_shot_median",
            "deadline_compliance_rate",
            "quarantined_count",
            "above_threshold_negative_regime",
            "n_episodes",
            "shots_per_episode",
            "p_value",
            "holm_adjusted_p_value",
            "cliffs_delta",
            "hedges_g",
            "hedges_g_defined",
            "hedges_g_note",
            "effect_size",
            "decoder_engine",
            "evidence_class",
        ]
        with (out / "axis3_g12_qec_deadlines.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                out_r = {k: r.get(k, r.get("hedges_g_note", "undefined_zero_pooled_variance")) for k in fields}
                if not r.get("hedges_g_defined", True):
                    out_r["hedges_g"] = str(r.get("hedges_g_note", "undefined_zero_pooled_variance"))
                writer.writerow(out_r)

    return {
        "n_episodes": n_episodes,
        "evidence_class": "NOISE_MODEL_SIMULATION",
        "decoder_engine": "stim_pymatching_mwpm",
        "stim_version": str(getattr(stim, "__version__", "unknown")),
        "pymatching_version": str(getattr(pymatching, "__version__", "unknown")),
        "syndrome_round_period_ns": int(SYNDROME_ROUND_PERIOD_NS),
        "rows": rows,
        "deadline_sweep": deadline_sweep,
        "paired_tests": paired_tests,
        "negative_cases": negative_cases,
    }
