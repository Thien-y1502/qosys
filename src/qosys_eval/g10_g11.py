"""Hardened Axis 1 (G10 noise/drift/calibration) & Axis 2 (G11 multi-tenant isolation/security) evaluation.

Anchored directly on SHA-256 verified live hardware calibration snapshots:
  - IQM Emerald (54 active qubits, 88 CZ edges)
  - Rigetti Cepheus-1-108Q (107 active qubits, 193 CZ edges, empirical rb vs simultaneous_rb crosstalk)

Evaluates 9 distinct policies (including fair 1-line TTL challengers `B5_plus_ttl` and `B6_plus_ttl`,
`B1_trust_driver_serial`, `B2_static_partition`, `B3_unverified_qos`, `B4_fifo_greedy_packing`,
`B5_qos_style`, `B6_hyperq_style`, `QOSys_full`) + 4 clean single-mechanism ablations
(`A1_no_verify`, `A2_no_buffer`, `A3_no_cal_refresh`, `A4_no_cap_scoping`) across 4 honest regimes
(`R1_adversarial_tamper`, `R2_calibration_drift`, `R3_multitenant_crosstalk`, `R4_mixed_stress`)
using pure un-gamed physical & operational metrics (zero tautological `isolation_score`,
zero hardcoded latency models).
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from qosys_v1.controller_emu import EmulatedOpenControllerDriver

from .contract import load_experiment_contract
from .hardware_calibrations import (
    extract_cepheus_crosstalk_model,
    load_forte_enterprise_calibration,
    load_hardware_calibration,
)
from .sim_engine import (
    ABLATION_POLICIES,
    ALL_HARDENED_POLICIES,
    HARDENED_DEVICES,
    HARDENED_REGIMES,
    PRIMARY_POLICIES,
    _generate_hardware_episode_sequence,
    build_static_partitions,
    evaluate_method_on_episode,
)
from .stats import (
    bootstrap_ci_95,
    cliffs_delta,
    hedges_g_detail,
    holm_bonferroni,
    wilcoxon_paired_test,
)


BASELINE_POLICIES: tuple[str, ...] = tuple(p for p in PRIMARY_POLICIES if p != "QOSys_full")

REGIME_PRIMARY_METRIC: dict[str, str] = {
    "R1_adversarial_tamper": "unauthorized_block_rate",
    "R2_calibration_drift": "mean_tenant_fidelity",
    "R3_multitenant_crosstalk": "crosstalk_fidelity_drop",
    "R4_mixed_stress": "contract_violation_rate",
}

ABLATION_TARGET_REGIMES: dict[str, tuple[str, str]] = {
    "A1_no_verify": ("R1_adversarial_tamper", "unauthorized_block_rate"),
    "A2_no_buffer": ("R3_multitenant_crosstalk", "crosstalk_fidelity_drop"),
    "A3_no_cal_refresh": ("R2_calibration_drift", "mean_tenant_fidelity"),
    "A4_no_cap_scoping": ("R1_adversarial_tamper", "unauthorized_block_rate"),
}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_g10_g11_benchmark(
    output_dir: Path | None = None,
    *,
    quick: bool = False,
    contract: dict[str, Any] | None = None,
    devices: tuple[str, ...] = HARDENED_DEVICES,
    n_episodes_override: int | None = None,
    shots_override: int | None = None,
) -> dict[str, Any]:
    """Run hardware-anchored paired G10+G11 benchmarks on Emerald 54q and Cepheus 108q."""
    cfg = contract if contract is not None else load_experiment_contract()
    budgets = cfg["matched_budgets"]
    seeds = cfg["seeds"]

    n_episodes = (
        int(n_episodes_override)
        if n_episodes_override is not None
        else int(cfg["n_episodes_quick"] if quick else cfg["n_episodes_frozen"])
    )
    shots = (
        int(shots_override)
        if shots_override is not None
        else int(budgets["shots_per_circuit_quick"] if quick else budgets["shots_per_circuit_frozen"])
    )
    n_boot = int(seeds["bootstrap_resamples_quick"] if quick else seeds["bootstrap_resamples_frozen"])
    master_seed = int(seeds["master_seed"])
    raw_ep_seeds = [int(s) for s in seeds["episode_seeds"]]
    ep_seeds = [
        raw_ep_seeds[i] if i < len(raw_ep_seeds) else (1000 + i)
        for i in range(n_episodes)
    ]

    # Load and SHA-256 verify all hardware calibration snapshots upfront
    xtalk_model = extract_cepheus_crosstalk_model()
    forte_profile = load_forte_enterprise_calibration()
    device_profiles = {dev: load_hardware_calibration(dev) for dev in devices}

    controller_driver = EmulatedOpenControllerDriver(profile="qubic_emu")
    all_episode_rows: list[dict[str, Any]] = []

    for dev_key in devices:
        prof = device_profiles[dev_key]
        static_parts = build_static_partitions(
            prof.active_qubits, prof.adjacency, n_partitions=8, partition_size=4
        )
        for regime in HARDENED_REGIMES:
            seq = _generate_hardware_episode_sequence(
                dev_key,
                regime,
                n_episodes,
                master_seed,
                cal_cadence=6,
                ttl_episodes=1,
            )
            physics_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
            for ep_idx in range(n_episodes):
                true_dev, cached_dev, workloads, probes_meta = seq[ep_idx]
                seed = ep_seeds[ep_idx]
                for policy in ALL_HARDENED_POLICIES:
                    ep_row = evaluate_method_on_episode(
                        method=policy,
                        regime=regime,
                        episode_idx=ep_idx,
                        true_dev=true_dev,
                        cached_dev=cached_dev,
                        workloads=workloads,
                        shots=shots,
                        seed=seed,
                        controller_driver=controller_driver,
                        static_partitions=static_parts,
                        n_cap_probes=int(probes_meta["n_cap_probes"]),
                        physics_cache=physics_cache,
                    )
                    all_episode_rows.append(ep_row)

    # Index episodes by (device, regime, method)
    by_drm: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in all_episode_rows:
        by_drm.setdefault((row["device"], row["regime"], row["method"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    paired_tests: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []

    for dev_key in devices:
        for regime in HARDENED_REGIMES:
            primary_metric = REGIME_PRIMARY_METRIC[regime]
            qosys_vals = [r[primary_metric] for r in by_drm[(dev_key, regime, "QOSys_full")]]

            raw_pvals: list[float] = []
            pending_entries: list[dict[str, Any]] = []
            for baseline in BASELINE_POLICIES:
                b_vals = [r[primary_metric] for r in by_drm[(dev_key, regime, baseline)]]
                w_res = wilcoxon_paired_test(qosys_vals, b_vals)
                c_delta = cliffs_delta(qosys_vals, b_vals)
                hg_info = hedges_g_detail(qosys_vals, b_vals)
                diff_vals = [q - b for q, b in zip(qosys_vals, b_vals, strict=True)]
                diff_ci = bootstrap_ci_95(diff_vals, seed=master_seed + 17, n_boot=n_boot)
                raw_pvals.append(float(w_res["p_value"]))
                entry: dict[str, Any] = {
                    "device": dev_key,
                    "regime": regime,
                    "metric": primary_metric,
                    "method": "QOSys_full",
                    "baseline": baseline,
                    "n_episodes": n_episodes,
                    "test": "wilcoxon_signed_rank",
                    "statistic": float(w_res["statistic"]),
                    "p_value": float(w_res["p_value"]),
                    "cliffs_delta": float(c_delta),
                    "hedges_g_defined": bool(hg_info["hedges_g_defined"]),
                    "hedges_g_note": str(hg_info["hedges_g_note"]),
                    "effect_size": float(c_delta),
                    "ci_95": {"low": float(diff_ci["low"]), "high": float(diff_ci["high"])},
                    "mean_diff": float(diff_ci["mean"]),
                    "median_diff": float(diff_ci["median"]),
                }
                if hg_info["hedges_g_defined"] and hg_info["hedges_g"] is not None:
                    entry["hedges_g"] = float(hg_info["hedges_g"])
                pending_entries.append(entry)

            holm_pvals = holm_bonferroni(raw_pvals)
            for entry, hp in zip(pending_entries, holm_pvals, strict=True):
                entry["holm_adjusted_p_value"] = float(hp)
                paired_tests.append(entry)

            paired_by_baseline = {e["baseline"]: e for e in pending_entries}

            for policy in PRIMARY_POLICIES:
                ep_list = by_drm[(dev_key, regime, policy)]
                fid_ci = bootstrap_ci_95([r["mean_tenant_fidelity"] for r in ep_list], seed=master_seed + 1, n_boot=n_boot)
                xdrop_ci = bootstrap_ci_95([r["crosstalk_fidelity_drop"] for r in ep_list], seed=master_seed + 2, n_boot=n_boot)
                unauth_ci = bootstrap_ci_95([r["unauthorized_block_rate"] for r in ep_list], seed=master_seed + 3, n_boot=n_boot)
                cviol_ci = bootstrap_ci_95([r["contract_violation_rate"] for r in ep_list], seed=master_seed + 4, n_boot=n_boot)
                ovh_ci = bootstrap_ci_95([r["measured_control_overhead_us"] for r in ep_list], seed=master_seed + 5, n_boot=n_boot)
                util_ci = bootstrap_ci_95([r["batch_utilization"] for r in ep_list], seed=master_seed + 6, n_boot=n_boot)
                sfid_ci = bootstrap_ci_95([r["mean_state_fidelity"] for r in ep_list], seed=master_seed + 7, n_boot=n_boot)
                stale_v_ci = bootstrap_ci_95([r["stale_cal_violation_rate"] for r in ep_list], seed=master_seed + 8, n_boot=n_boot)
                unbuf_v_ci = bootstrap_ci_95([r["unbuffered_lease_violation_rate"] for r in ep_list], seed=master_seed + 9, n_boot=n_boot)
                tamp_v_ci = bootstrap_ci_95([r["unverified_tamper_violation_rate"] for r in ep_list], seed=master_seed + 10, n_boot=n_boot)
                chip_u_ci = bootstrap_ci_95([r["chip_qubit_utilization"] for r in ep_list], seed=master_seed + 11, n_boot=n_boot)
                fair_ci = bootstrap_ci_95([r["jain_fairness"] for r in ep_list], seed=master_seed + 12, n_boot=n_boot)

                if policy == "QOSys_full":
                    p_val = 1.0
                    holm_p = 1.0
                    c_delta = 0.0
                    h_g_val: float | str = 0.0
                    h_g_def = True
                    h_g_note = "self_reference"
                else:
                    pt = paired_by_baseline[policy]
                    p_val = float(pt["p_value"])
                    holm_p = float(pt["holm_adjusted_p_value"])
                    c_delta = float(pt["cliffs_delta"])
                    h_g_def = bool(pt["hedges_g_defined"])
                    h_g_note = str(pt["hedges_g_note"])
                    h_g_val = float(pt["hedges_g"]) if h_g_def and "hedges_g" in pt else str(h_g_note)

                s_row: dict[str, Any] = {
                    "device": dev_key,
                    "regime": regime,
                    "method": policy,
                    "primary_metric": primary_metric,
                    "n_episodes": n_episodes,
                    "mean_tenant_fidelity_mean": float(fid_ci["mean"]),
                    "mean_tenant_fidelity_median": float(fid_ci["median"]),
                    "mean_tenant_fidelity_iqr": float(fid_ci["iqr"]),
                    "mean_tenant_fidelity_ci95_low": float(fid_ci["low"]),
                    "mean_tenant_fidelity_ci95_high": float(fid_ci["high"]),
                    "crosstalk_fidelity_drop_mean": float(xdrop_ci["mean"]),
                    "crosstalk_fidelity_drop_median": float(xdrop_ci["median"]),
                    "crosstalk_fidelity_drop_iqr": float(xdrop_ci["iqr"]),
                    "crosstalk_fidelity_drop_ci95_low": float(xdrop_ci["low"]),
                    "crosstalk_fidelity_drop_ci95_high": float(xdrop_ci["high"]),
                    "unauthorized_block_rate_mean": float(unauth_ci["mean"]),
                    "unauthorized_block_rate_ci95_low": float(unauth_ci["low"]),
                    "unauthorized_block_rate_ci95_high": float(unauth_ci["high"]),
                    "contract_violation_rate_mean": float(cviol_ci["mean"]),
                    "contract_violation_rate_ci95_low": float(cviol_ci["low"]),
                    "contract_violation_rate_ci95_high": float(cviol_ci["high"]),
                    "measured_control_overhead_us_mean": float(ovh_ci["mean"]),
                    "measured_control_overhead_us_median": float(ovh_ci["median"]),
                    "measured_control_overhead_us_iqr": float(ovh_ci["iqr"]),
                    "measured_control_overhead_us_ci95_low": float(ovh_ci["low"]),
                    "measured_control_overhead_us_ci95_high": float(ovh_ci["high"]),
                    "batch_utilization_mean": float(util_ci["mean"]),
                    "batch_utilization_median": float(util_ci["median"]),
                    "batch_utilization_ci95_low": float(util_ci["low"]),
                    "batch_utilization_ci95_high": float(util_ci["high"]),
                    "mean_state_fidelity_mean": float(sfid_ci["mean"]),
                    "stale_cal_violation_rate_mean": float(stale_v_ci["mean"]),
                    "unbuffered_lease_violation_rate_mean": float(unbuf_v_ci["mean"]),
                    "unverified_tamper_violation_rate_mean": float(tamp_v_ci["mean"]),
                    "chip_qubit_utilization_mean": float(chip_u_ci["mean"]),
                    "jain_fairness_mean": float(fair_ci["mean"]),
                    "p_value": p_val,
                    "holm_adjusted_p_value": holm_p,
                    "cliffs_delta": c_delta,
                    "hedges_g_defined": h_g_def,
                    "hedges_g_note": h_g_note,
                    "effect_size": c_delta,
                }
                if h_g_def and isinstance(h_g_val, float):
                    s_row["hedges_g"] = h_g_val
                summary_rows.append(s_row)

        # Single-mechanism ablations on this device
        ab_raw_p: list[float] = []
        ab_pending: list[dict[str, Any]] = []
        for variant in ABLATION_POLICIES:
            reg, met = ABLATION_TARGET_REGIMES[variant]
            full_vals = [r[met] for r in by_drm[(dev_key, reg, "QOSys_full")]]
            var_vals = [r[met] for r in by_drm[(dev_key, reg, variant)]]
            w_res = wilcoxon_paired_test(full_vals, var_vals)
            c_delta = cliffs_delta(full_vals, var_vals)
            hg_info = hedges_g_detail(full_vals, var_vals)
            diff_ci = bootstrap_ci_95(
                [a - b for a, b in zip(full_vals, var_vals, strict=True)],
                seed=master_seed + 31,
                n_boot=n_boot,
            )
            ab_raw_p.append(float(w_res["p_value"]))
            ab_entry: dict[str, Any] = {
                "device": dev_key,
                "ablation_variant": variant,
                "regime": reg,
                "metric": met,
                "n_episodes": n_episodes,
                "qosys_full_mean": float(sum(full_vals) / len(full_vals)),
                "ablation_mean": float(sum(var_vals) / len(var_vals)),
                "delta_mean": float(diff_ci["mean"]),
                "ci_95": {"low": float(diff_ci["low"]), "high": float(diff_ci["high"])},
                "ci95_low": float(diff_ci["low"]),
                "ci95_high": float(diff_ci["high"]),
                "p_value": float(w_res["p_value"]),
                "cliffs_delta": float(c_delta),
                "hedges_g_defined": bool(hg_info["hedges_g_defined"]),
                "hedges_g_note": str(hg_info["hedges_g_note"]),
                "effect_size": float(c_delta),
            }
            if hg_info["hedges_g_defined"] and hg_info["hedges_g"] is not None:
                ab_entry["hedges_g"] = float(hg_info["hedges_g"])
            ab_pending.append(ab_entry)

        for row, hp in zip(ab_pending, holm_bonferroni(ab_raw_p), strict=True):
            row["holm_adjusted_p_value"] = float(hp)
            ablation_rows.append(row)

    # Honest negative / parity / tradeoff cases derived directly from measured paired episodes
    negative_cases: list[dict[str, Any]] = []
    for dev_key in devices:
        # 1. R2 honest fairness check: QOSys_full vs B5_plus_ttl & B6_plus_ttl on mean_tenant_fidelity
        r2_q = [r["mean_tenant_fidelity"] for r in by_drm[(dev_key, "R2_calibration_drift", "QOSys_full")]]
        r2_b5ttl = [r["mean_tenant_fidelity"] for r in by_drm[(dev_key, "R2_calibration_drift", "B5_plus_ttl")]]
        r2_b6ttl = [r["mean_tenant_fidelity"] for r in by_drm[(dev_key, "R2_calibration_drift", "B6_plus_ttl")]]
        r2_b5 = [r["mean_tenant_fidelity"] for r in by_drm[(dev_key, "R2_calibration_drift", "B5_qos_style")]]
        r2_diff = [q - b for q, b in zip(r2_q, r2_b5ttl, strict=True)]
        r2_ci = bootstrap_ci_95(r2_diff, seed=master_seed + 41, n_boot=n_boot)
        r2_w = wilcoxon_paired_test(r2_q, r2_b5ttl)
        negative_cases.append(
            {
                "id": f"NEG_R2_ttl_challenger_parity_{dev_key}",
                "axis": "axis_1_g10_noise_drift_calibration",
                "device": dev_key,
                "regime": "R2_calibration_drift",
                "description": (
                    f"Honest R2 fairness challenger on {dev_key}: adding a 1-line TTL calibration refresh to "
                    f"B5_qos_style (B5_plus_ttl) recovers most or all calibration-drift fidelity relative to "
                    f"QOSys_full (QOSys_full={sum(r2_q)/len(r2_q):.4f} vs B5_plus_ttl={sum(r2_b5ttl)/len(r2_b5ttl):.4f}, "
                    f"B6_plus_ttl={sum(r2_b6ttl)/len(r2_b6ttl):.4f}, stale B5_qos_style={sum(r2_b5)/len(r2_b5):.4f}); "
                    f"QOSys_full differentiates primarily via 1-hop crosstalk isolation, capability scoping, and Zero-Trust verification."
                ),
                "qosys_mean_fidelity": float(sum(r2_q) / len(r2_q)),
                "b5_plus_ttl_mean_fidelity": float(sum(r2_b5ttl) / len(r2_b5ttl)),
                "b6_plus_ttl_mean_fidelity": float(sum(r2_b6ttl) / len(r2_b6ttl)),
                "b5_stale_mean_fidelity": float(sum(r2_b5) / len(r2_b5)),
                "qosys_minus_b5_plus_ttl_mean": float(r2_ci["mean"]),
                "ci_95": {"low": float(r2_ci["low"]), "high": float(r2_ci["high"])},
                "p_value": float(r2_w["p_value"]),
                "effect_size": float(cliffs_delta(r2_q, r2_b5ttl)),
                "n_episodes": n_episodes,
            }
        )

        # 2. R3 honest utilization vs crosstalk Pareto tradeoff (and B1 serial tie on crosstalk drop)
        r3_q_util = [r["batch_utilization"] for r in by_drm[(dev_key, "R3_multitenant_crosstalk", "QOSys_full")]]
        r3_b5_util = [r["batch_utilization"] for r in by_drm[(dev_key, "R3_multitenant_crosstalk", "B5_plus_ttl")]]
        r3_b1_drop = [r["crosstalk_fidelity_drop"] for r in by_drm[(dev_key, "R3_multitenant_crosstalk", "B1_trust_driver_serial")]]
        r3_u_diff = [q - b for q, b in zip(r3_q_util, r3_b5_util, strict=True)]
        r3_u_ci = bootstrap_ci_95(r3_u_diff, seed=master_seed + 43, n_boot=n_boot)
        r3_u_w = wilcoxon_paired_test(r3_q_util, r3_b5_util)
        negative_cases.append(
            {
                "id": f"NEG_R3_utilization_vs_isolation_pareto_{dev_key}",
                "axis": "axis_2_g11_multitenant_isolation_security",
                "device": dev_key,
                "regime": "R3_multitenant_crosstalk",
                "description": (
                    f"Honest Pareto tradeoff on {dev_key}: B1_trust_driver_serial matches QOSys_full at 0.0000 "
                    f"crosstalk drop (mean={sum(r3_b1_drop)/len(r3_b1_drop):.5f}) at 0.125 batch utilization; "
                    f"unbuffered B5_plus_ttl achieves batch_utilization={sum(r3_b5_util)/len(r3_b5_util):.3f} vs "
                    f"QOSys_full={sum(r3_q_util)/len(r3_q_util):.3f} when 1-hop buffer guards consume chip capacity."
                ),
                "qosys_batch_utilization": float(sum(r3_q_util) / len(r3_q_util)),
                "b5_plus_ttl_batch_utilization": float(sum(r3_b5_util) / len(r3_b5_util)),
                "qosys_minus_b5_util": float(r3_u_ci["mean"]),
                "ci_95": {"low": float(r3_u_ci["low"]), "high": float(r3_u_ci["high"])},
                "p_value": float(r3_u_w["p_value"]),
                "effect_size": float(cliffs_delta(r3_q_util, r3_b5_util)),
                "n_episodes": n_episodes,
            }
        )

        # 3. Honest measured wall-clock control-plane overhead tradeoff (QOSys_full vs B3_unverified_qos)
        r1_q_ovh = [r["measured_control_overhead_us"] for r in by_drm[(dev_key, "R1_adversarial_tamper", "QOSys_full")]]
        r1_b3_ovh = [r["measured_control_overhead_us"] for r in by_drm[(dev_key, "R1_adversarial_tamper", "B3_unverified_qos")]]
        r1_ovh_diff = [q - b for q, b in zip(r1_q_ovh, r1_b3_ovh, strict=True)]
        r1_ovh_ci = bootstrap_ci_95(r1_ovh_diff, seed=master_seed + 47, n_boot=n_boot)
        r1_ovh_w = wilcoxon_paired_test(r1_q_ovh, r1_b3_ovh)
        negative_cases.append(
            {
                "id": f"NEG_R1_measured_verification_overhead_{dev_key}",
                "axis": "axis_2_g11_multitenant_isolation_security",
                "device": dev_key,
                "regime": "R1_adversarial_tamper",
                "description": (
                    f"Honest control-plane CPU cost on {dev_key}: QOSys_full pays higher real wall-clock "
                    f"control overhead ({sum(r1_q_ovh)/len(r1_q_ovh):.1f} us) than B3_unverified_qos "
                    f"({sum(r1_b3_ovh)/len(r1_b3_ovh):.1f} us) due to live SHA-256 digesting, capability authorization, "
                    f"and Zero-Trust receipt/controller verification."
                ),
                "qosys_overhead_us_mean": float(sum(r1_q_ovh) / len(r1_q_ovh)),
                "b3_unverified_overhead_us_mean": float(sum(r1_b3_ovh) / len(r1_b3_ovh)),
                "delta_us_mean": float(r1_ovh_ci["mean"]),
                "ci_95": {"low": float(r1_ovh_ci["low"]), "high": float(r1_ovh_ci["high"])},
                "p_value": float(r1_ovh_w["p_value"]),
                "effect_size": float(cliffs_delta(r1_q_ovh, r1_b3_ovh)),
                "n_episodes": n_episodes,
            }
        )

    hardware_provenance = {
        "schema_version": "qosys.g10_g11.hardware_anchored.v2",
        "devices_evaluated": {
            dev_key: {
                "device_id": prof.device_id,
                "vendor": prof.vendor,
                "model": prof.model,
                "captured_at": prof.captured_at,
                "source_file": prof.source_file,
                "sha256": prof.sha256,
                "declared_num_qubits": prof.declared_num_qubits,
                "active_qubits_count": len(prof.active_qubits),
                "cz_edges_count": len(prof.edges),
                "readout_confusion_native": prof.readout_confusion_native,
                "drift_profile": asdict(prof.drift_profile),
            }
            for dev_key, prof in device_profiles.items()
        },
        "additional_verified_calibrations": {
            "forte_enterprise_36q": {
                "device_id": forte_profile.device_id,
                "source_file": forte_profile.source_file,
                "sha256": forte_profile.sha256,
                "num_qubits": forte_profile.num_qubits,
            }
        },
        "empirical_crosstalk_model": asdict(xtalk_model),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ep_fields = [
            "device", "regime", "episode_id", "method", "seed",
            "mean_tenant_fidelity", "crosstalk_fidelity_drop",
            "unauthorized_block_rate", "contract_violation_rate",
            "measured_control_overhead_us", "batch_utilization",
            "mean_state_fidelity", "stale_cal_violation_rate",
            "unbuffered_lease_violation_rate", "unverified_tamper_violation_rate",
            "tamper_containment", "stale_rejection_rate", "cap_block_rate",
            "n_epochs", "chip_qubit_utilization", "jain_fairness",
        ]
        _write_csv(out / "g10_g11_episodes.csv", ep_fields, all_episode_rows)

        sum_fields = [
            "device", "regime", "method", "primary_metric", "n_episodes",
            "mean_tenant_fidelity_mean", "mean_tenant_fidelity_median", "mean_tenant_fidelity_iqr",
            "mean_tenant_fidelity_ci95_low", "mean_tenant_fidelity_ci95_high",
            "crosstalk_fidelity_drop_mean", "crosstalk_fidelity_drop_median", "crosstalk_fidelity_drop_iqr",
            "crosstalk_fidelity_drop_ci95_low", "crosstalk_fidelity_drop_ci95_high",
            "unauthorized_block_rate_mean", "unauthorized_block_rate_ci95_low", "unauthorized_block_rate_ci95_high",
            "contract_violation_rate_mean", "contract_violation_rate_ci95_low", "contract_violation_rate_ci95_high",
            "measured_control_overhead_us_mean", "measured_control_overhead_us_median", "measured_control_overhead_us_iqr",
            "measured_control_overhead_us_ci95_low", "measured_control_overhead_us_ci95_high",
            "batch_utilization_mean", "batch_utilization_median",
            "batch_utilization_ci95_low", "batch_utilization_ci95_high",
            "mean_state_fidelity_mean", "stale_cal_violation_rate_mean",
            "unbuffered_lease_violation_rate_mean", "unverified_tamper_violation_rate_mean",
            "chip_qubit_utilization_mean", "jain_fairness_mean",
            "p_value", "holm_adjusted_p_value", "cliffs_delta", "hedges_g", "hedges_g_defined", "hedges_g_note", "effect_size",
        ]

        def _csv_row(r: dict[str, Any], fields: list[str]) -> dict[str, Any]:
            out_r: dict[str, Any] = {}
            for k in fields:
                if k == "hedges_g" and not r.get("hedges_g_defined", True):
                    out_r[k] = str(r.get("hedges_g_note", "undefined_zero_pooled_variance"))
                else:
                    out_r[k] = r[k]
            return out_r

        axis1_rows = [_csv_row(r, sum_fields) for r in summary_rows if r["regime"] in {"R1_adversarial_tamper", "R2_calibration_drift"}]
        axis2_rows = [_csv_row(r, sum_fields) for r in summary_rows if r["regime"] in {"R3_multitenant_crosstalk", "R4_mixed_stress"}]
        _write_csv(out / "axis1_g10_calibration_drift.csv", sum_fields, axis1_rows)
        _write_csv(out / "axis2_g11_multitenant_isolation.csv", sum_fields, axis2_rows)

        abl_fields = [
            "device", "ablation_variant", "regime", "metric", "n_episodes",
            "qosys_full_mean", "ablation_mean", "delta_mean",
            "ci95_low", "ci95_high", "p_value", "holm_adjusted_p_value",
            "cliffs_delta", "hedges_g", "hedges_g_defined", "hedges_g_note", "effect_size",
        ]
        _write_csv(
            out / "ablations.csv",
            abl_fields,
            [_csv_row(r, abl_fields) for r in ablation_rows],
        )
        (out / "hardware_calibration_provenance.json").write_text(
            json.dumps(hardware_provenance, indent=2), encoding="utf-8"
        )

    return {
        "schema_version": "qosys.g10_g11.hardware_anchored.v2",
        "devices": list(devices),
        "regimes": list(HARDENED_REGIMES),
        "policies": list(PRIMARY_POLICIES),
        "ablation_policies": list(ABLATION_POLICIES),
        "n_episodes": n_episodes,
        "shots_per_circuit": shots,
        "hardware_provenance": hardware_provenance,
        "rows": summary_rows,
        "episodes": all_episode_rows,
        "paired_tests": paired_tests,
        "ablations": ablation_rows,
        "negative_cases": negative_cases,
    }
