"""Axis 5: Directly measured native QEMU TCG HPET OS overhead (blocking-IPC upgrade) vs B3_monolithic_python."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from qosys_v1.executor import VirtualQPUV1Controller

from .contract import REPO_ROOT
from .stats import bootstrap_ci_95, bootstrap_diff_ci_95, cliffs_delta, hedges_g_detail, mann_whitney_u_test


DEFAULT_G7_OVERHEAD_CSV = REPO_ROOT / "evidence" / "g7" / "g7_native_qemu_overhead_2026-12-02.csv"
DEFAULT_G7_OVERHEAD_JSON = REPO_ROOT / "evidence" / "g7" / "g7_native_qemu_overhead_2026-12-02.json"
DEFAULT_G7_BEFORE_AFTER_JSON = REPO_ROOT / "evidence" / "g7" / "g7_blocking_ipc_before_after_2026-12-02.json"


def _load_g7_raw_measurements(
    *,
    g7_json_path: Path | None,
    g7_csv_path: Path | None,
) -> tuple[dict[tuple[str, str], list[float]], int, str, str]:
    """Load per-run HPET measurements from G7 JSON (default) or explicit CSV and cross-verify."""
    grouped: dict[tuple[str, str], list[float]] = {}
    frequency_hz = 100_000_000

    # When caller passes an explicit custom g7_csv_path without g7_json_path, honor CSV directly.
    if g7_csv_path is not None and g7_json_path is None:
        csv_path = Path(g7_csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing frozen G7 QEMU overhead CSV: {csv_path}")
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["component"], row["metric"])
                grouped.setdefault(key, []).append(float(row["per_call_ns"]))
                frequency_hz = int(row.get("frequency_hz", frequency_hz))
        if not grouped:
            raise ValueError(f"No rows found in G7 QEMU overhead CSV: {csv_path}")
        rel_csv = str(csv_path.relative_to(REPO_ROOT)).replace("\\", "/") if csv_path.is_relative_to(REPO_ROOT) else str(csv_path)
        return grouped, frequency_hz, rel_csv, rel_csv

    json_path = Path(g7_json_path) if g7_json_path is not None else DEFAULT_G7_OVERHEAD_JSON
    csv_path = Path(g7_csv_path) if g7_csv_path is not None else DEFAULT_G7_OVERHEAD_CSV
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing frozen G7 QEMU overhead JSON: {json_path}")

    g7_data = json.loads(json_path.read_text(encoding="utf-8"))
    frequency_hz = int(g7_data.get("frequency_hz", 100_000_000))
    raw_rows = g7_data.get("raw_measurements", [])
    for row in raw_rows:
        key = (str(row["component"]), str(row["metric"]))
        grouped.setdefault(key, []).append(float(row["per_call_ns"]))

    if not grouped:
        raise ValueError(f"No raw_measurements found in G7 QEMU overhead JSON: {json_path}")

    # Cross-check against frozen CSV when present to guarantee zero JSON/CSV divergence
    if csv_path.is_file():
        csv_grouped: dict[tuple[str, str], list[float]] = {}
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["component"], row["metric"])
                csv_grouped.setdefault(key, []).append(float(row["per_call_ns"]))
        if set(csv_grouped.keys()) != set(grouped.keys()):
            raise ValueError(f"Metric key mismatch between {json_path} and {csv_path}")
        for key, vals in grouped.items():
            cvals = csv_grouped[key]
            if len(vals) != len(cvals) or any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6) for a, b in zip(vals, cvals, strict=True)):
                raise ValueError(f"Measurement mismatch for {key} between {json_path} and {csv_path}")

    rel_json = str(json_path.relative_to(REPO_ROOT)).replace("\\", "/") if json_path.is_relative_to(REPO_ROOT) else str(json_path)
    rel_csv = str(csv_path.relative_to(REPO_ROOT)).replace("\\", "/") if csv_path.is_relative_to(REPO_ROOT) else str(csv_path)
    return grouped, frequency_hz, rel_json, rel_csv


def _load_blocking_ipc_comparison(
    before_after_path: Path | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Load H1 blocking-IPC BEFORE vs AFTER comparison metrics and tabular CSV rows."""
    ba_path = Path(before_after_path) if before_after_path is not None else DEFAULT_G7_BEFORE_AFTER_JSON
    if not ba_path.is_file():
        return None, []

    raw = json.loads(ba_path.read_text(encoding="utf-8"))
    official = list(raw.get("official_8_metrics_before_vs_after", []))
    derived = dict(raw.get("derived_ipc_and_scheduler_before_vs_after", {}))
    off_by_metric = {str(item["metric"]): item for item in official}

    cold_rpc = off_by_metric.get("app_qexecd_ipc_roundtrip", {})
    qhal_rt = off_by_metric.get("qhal_driver_roundtrip", {})
    warm_rpc = derived.get("att_s_02_warm_bell_service_duration_ns", {})
    cancel_rpc = derived.get("cancel_win_service_duration_ns", {})
    send_wake = derived.get("att_p_01_send_to_qexecd_wake_ns_after", {})
    reply_wake = derived.get("att_p_01_reply_to_app_wake_ns_after", {})
    pure_ipc = derived.get("att_p_01_pure_app_ipc_overhead_ns_after", {})
    app_sys = derived.get("app_primary_syscalls", {})
    ideal_sys = derived.get("qdriver_ideal_syscalls", {})
    alt_sys = derived.get("qdriver_alternate_syscalls", {})
    timer_ticks = derived.get("timer_ticks", {})
    task_switches = derived.get("task_switches", {})
    cpl3_preempts = derived.get("cpl3_timer_preemptions", {})

    warm_before_med = float(warm_rpc.get("before", {}).get("median", 0.0))
    warm_after_med = float(warm_rpc.get("after", {}).get("median", 0.0))
    warm_speedup_med = round(warm_before_med / warm_after_med, 3) if warm_after_med > 0.0 else 0.0

    rel_ba = str(ba_path.relative_to(REPO_ROOT)).replace("\\", "/") if ba_path.is_relative_to(REPO_ROOT) else str(ba_path)
    summary_block: dict[str, Any] = {
        "source_json": rel_ba,
        "date": str(raw.get("date", "2026-12-02")),
        "workstream": str(raw.get("workstream", "H1_BLOCKING_IPC_SCHEDULER_UPGRADE")),
        "clock_source": str(raw.get("clock_source", "ACPI_HPET_100MHZ_DIRECT")),
        "evidence_class": str(raw.get("evidence_class", "QEMU_TCG_NATIVE_KERNEL")),
        "physical_qpu_executed": bool(raw.get("physical_qpu_executed", False)),
        "g7_acceptance_status": str(raw.get("g7_acceptance_status", "")),
        "substitution_pair_status": str(raw.get("substitution_pair_status", "")),
        "warm_steady_state_rpc": {
            "before_mean_ns": float(warm_rpc.get("before", {}).get("mean", 0.0)),
            "before_median_ns": warm_before_med,
            "before_min_ns": float(warm_rpc.get("before", {}).get("min", 0.0)),
            "before_max_ns": float(warm_rpc.get("before", {}).get("max", 0.0)),
            "after_mean_ns": float(warm_rpc.get("after", {}).get("mean", 0.0)),
            "after_median_ns": warm_after_med,
            "after_min_ns": float(warm_rpc.get("after", {}).get("min", 0.0)),
            "after_max_ns": float(warm_rpc.get("after", {}).get("max", 0.0)),
            "speedup_mean_x": float(warm_rpc.get("speedup_mean_x", 0.0)),
            "speedup_median_x": warm_speedup_med,
        },
        "cold_first_request_rpc": {
            "before_mean_ns": float(cold_rpc.get("before_mean_per_call_ns", 0.0)),
            "before_median_ns": float(cold_rpc.get("before_median_per_call_ns", 0.0)),
            "before_min_ns": float(cold_rpc.get("before_min_per_call_ns", 0.0)),
            "before_max_ns": float(cold_rpc.get("before_max_per_call_ns", 0.0)),
            "after_mean_ns": float(cold_rpc.get("after_mean_per_call_ns", 0.0)),
            "after_median_ns": float(cold_rpc.get("after_median_per_call_ns", 0.0)),
            "after_min_ns": float(cold_rpc.get("after_min_per_call_ns", 0.0)),
            "after_max_ns": float(cold_rpc.get("after_max_per_call_ns", 0.0)),
            "speedup_mean_x": float(cold_rpc.get("speedup_mean_x", 0.0)),
            "speedup_median_x": float(cold_rpc.get("speedup_median_x", 0.0)),
            "speedup_min_to_min_x": float(cold_rpc.get("speedup_min_to_min_x", 0.0)),
        },
        "qhal_driver_roundtrip": {
            "before_mean_ns": float(qhal_rt.get("before_mean_per_call_ns", 0.0)),
            "before_median_ns": float(qhal_rt.get("before_median_per_call_ns", 0.0)),
            "after_mean_ns": float(qhal_rt.get("after_mean_per_call_ns", 0.0)),
            "after_median_ns": float(qhal_rt.get("after_median_per_call_ns", 0.0)),
            "speedup_mean_x": float(qhal_rt.get("speedup_mean_x", 0.0)),
            "speedup_median_x": float(qhal_rt.get("speedup_median_x", 0.0)),
            "speedup_min_to_min_x": float(qhal_rt.get("speedup_min_to_min_x", 0.0)),
        },
        "cancel_win_rpc": {
            "before_mean_ns": float(cancel_rpc.get("before", {}).get("mean", 0.0)),
            "before_median_ns": float(cancel_rpc.get("before", {}).get("median", 0.0)),
            "after_mean_ns": float(cancel_rpc.get("after", {}).get("mean", 0.0)),
            "after_median_ns": float(cancel_rpc.get("after", {}).get("median", 0.0)),
            "speedup_mean_x": float(cancel_rpc.get("speedup_mean_x", 0.0)),
        },
        "one_way_ipc_wake_cr3_switch": {
            "send_to_qexecd_wake_mean_ns": float(send_wake.get("mean", 0.0)),
            "send_to_qexecd_wake_median_ns": float(send_wake.get("median", 0.0)),
            "send_to_qexecd_wake_min_ns": float(send_wake.get("min", 0.0)),
            "send_to_qexecd_wake_max_ns": float(send_wake.get("max", 0.0)),
            "reply_to_app_wake_mean_ns": float(reply_wake.get("mean", 0.0)),
            "reply_to_app_wake_median_ns": float(reply_wake.get("median", 0.0)),
            "pure_app_ipc_overhead_mean_ns": float(pure_ipc.get("mean", 0.0)),
            "pure_app_ipc_overhead_median_ns": float(pure_ipc.get("median", 0.0)),
        },
        "spin_poll_syscall_reductions": {
            "app_primary": {
                "before_mean": float(app_sys.get("before", {}).get("mean", 0.0)),
                "after_mean": float(app_sys.get("after", {}).get("mean", 0.0)),
                "reduction_x": float(app_sys.get("reduction_x", 0.0)),
            },
            "qdriver_ideal": {
                "before_mean": float(ideal_sys.get("before", {}).get("mean", 0.0)),
                "after_mean": float(ideal_sys.get("after", {}).get("mean", 0.0)),
                "reduction_x": float(ideal_sys.get("reduction_x", 0.0)),
            },
            "qdriver_alternate": {
                "before_mean": float(alt_sys.get("before", {}).get("mean", 0.0)),
                "after_mean": float(alt_sys.get("after", {}).get("mean", 0.0)),
                "reduction_x": float(alt_sys.get("reduction_x", 0.0)),
            },
        },
        "scheduler_counters": {
            "timer_ticks_before_mean": float(timer_ticks.get("before", {}).get("mean", 0.0)),
            "timer_ticks_after_mean": float(timer_ticks.get("after", {}).get("mean", 0.0)),
            "task_switches_before_mean": float(task_switches.get("before", {}).get("mean", 0.0)),
            "task_switches_after_mean": float(task_switches.get("after", {}).get("mean", 0.0)),
            "cpl3_timer_preemptions_before_mean": float(cpl3_preempts.get("before", {}).get("mean", 0.0)),
            "cpl3_timer_preemptions_after_mean": float(cpl3_preempts.get("after", {}).get("mean", 0.0)),
        },
        "official_8_metrics": official,
    }

    csv_rows: list[dict[str, Any]] = []
    for item in official:
        csv_rows.append(
            {
                "category": "official_hpet_ns",
                "component": item["component"],
                "metric": item["metric"],
                "unit": "ns",
                "before_mean": float(item["before_mean_per_call_ns"]),
                "before_median": float(item["before_median_per_call_ns"]),
                "after_mean": float(item["after_mean_per_call_ns"]),
                "after_median": float(item["after_median_per_call_ns"]),
                "improvement_mean_x": float(item["speedup_mean_x"]),
                "improvement_median_x": float(item["speedup_median_x"]),
                "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
            }
        )
    for label, comp, obj, unit in (
        ("warm_steady_state_rpc_ns", "app.primary", warm_rpc, "ns"),
        ("cancel_win_rpc_ns", "app.primary", cancel_rpc, "ns"),
    ):
        b_med = float(obj.get("before", {}).get("median", 0.0))
        a_med = float(obj.get("after", {}).get("median", 0.0))
        csv_rows.append(
            {
                "category": "derived_ipc_ns",
                "component": comp,
                "metric": label,
                "unit": unit,
                "before_mean": float(obj.get("before", {}).get("mean", 0.0)),
                "before_median": b_med,
                "after_mean": float(obj.get("after", {}).get("mean", 0.0)),
                "after_median": a_med,
                "improvement_mean_x": float(obj.get("speedup_mean_x", 0.0)),
                "improvement_median_x": round(b_med / a_med, 3) if a_med > 0.0 else 0.0,
                "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
            }
        )
    for label, comp, obj in (
        ("one_way_send_to_qexecd_wake_ns", "kernel.ipc", send_wake),
        ("one_way_reply_to_app_wake_ns", "kernel.ipc", reply_wake),
        ("pure_app_ipc_roundtrip_overhead_ns", "kernel.ipc", pure_ipc),
    ):
        csv_rows.append(
            {
                "category": "blocking_ipc_wake_ns",
                "component": comp,
                "metric": label,
                "unit": "ns",
                "before_mean": "",
                "before_median": "",
                "after_mean": float(obj.get("mean", 0.0)),
                "after_median": float(obj.get("median", 0.0)),
                "improvement_mean_x": "",
                "improvement_median_x": "",
                "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
            }
        )
    for label, comp, obj in (
        ("app_primary_syscalls", "app.primary", app_sys),
        ("qdriver_ideal_syscalls", "qdriver.ideal", ideal_sys),
        ("qdriver_alternate_syscalls", "qdriver.alternate", alt_sys),
    ):
        b_med = float(obj.get("before", {}).get("median", 0.0))
        a_med = float(obj.get("after", {}).get("median", 0.0))
        csv_rows.append(
            {
                "category": "syscall_count_reduction",
                "component": comp,
                "metric": label,
                "unit": "syscalls",
                "before_mean": float(obj.get("before", {}).get("mean", 0.0)),
                "before_median": b_med,
                "after_mean": float(obj.get("after", {}).get("mean", 0.0)),
                "after_median": a_med,
                "improvement_mean_x": float(obj.get("reduction_x", 0.0)),
                "improvement_median_x": round(b_med / a_med, 3) if a_med > 0.0 else 0.0,
                "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
            }
        )
    for label, obj in (
        ("timer_ticks", timer_ticks),
        ("task_switches", task_switches),
        ("cpl3_timer_preemptions", cpl3_preempts),
    ):
        b_mean = float(obj.get("before", {}).get("mean", 0.0))
        a_mean = float(obj.get("after", {}).get("mean", 0.0))
        b_med = float(obj.get("before", {}).get("median", 0.0))
        a_med = float(obj.get("after", {}).get("median", 0.0))
        csv_rows.append(
            {
                "category": "scheduler_counter",
                "component": "kernel.sched",
                "metric": label,
                "unit": "count",
                "before_mean": b_mean,
                "before_median": b_med,
                "after_mean": a_mean,
                "after_median": a_med,
                "improvement_mean_x": round(b_mean / a_mean, 3) if a_mean > 0.0 else 0.0,
                "improvement_median_x": round(b_med / a_med, 3) if a_med > 0.0 else 0.0,
                "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
            }
        )

    return summary_block, csv_rows


def measure_qemu_vs_monolithic_overhead(
    *,
    n_episodes: int = 40,
    g7_csv_path: Path | None = None,
    g7_json_path: Path | None = None,
    g7_before_after_path: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 20261202,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Ingest measured blocking-IPC QEMU HPET overhead & BEFORE/AFTER comparison vs B3_monolithic_python."""
    if n_episodes < 30:
        raise ValueError(f"n_episodes must be >= 30, got {n_episodes}")

    grouped, frequency_hz, g7_source_json, g7_source_csv = _load_g7_raw_measurements(
        g7_json_path=g7_json_path,
        g7_csv_path=g7_csv_path,
    )
    ba_summary, ba_csv_rows = _load_blocking_ipc_comparison(g7_before_after_path)

    # Benchmark B3_monolithic_python in-process execution of the exact same Bell workload
    ctrl = VirtualQPUV1Controller()
    bell_req = {
        "contract_version": "qosys.exec.v1",
        "request_id": "m3-overhead-bell",
        "backend": "vqpu.local",
        "qubits": 2,
        "shots": 16,
        "seed": 7,
        "requirements": {"physical_qpu": False},
        "program": [
            {"gate": "H", "targets": [0]},
            {"gate": "CX", "targets": [0, 1]},
            {"gate": "MEASURE_ALL", "targets": []},
        ],
    }
    # Warm up 3 calls before timing
    for _ in range(3):
        ctrl.execute(bell_req)

    mono_latencies_ns: list[float] = []
    for _ in range(n_episodes):
        t0 = time.perf_counter_ns()
        res = ctrl.execute(bell_req)
        t1 = time.perf_counter_ns()
        if res["status"] != "COMPLETED":
            raise RuntimeError("Monolithic Python baseline failed during overhead benchmark")
        mono_latencies_ns.append(float(max(1, t1 - t0)))

    mono_stats = bootstrap_ci_95(mono_latencies_ns, seed=seed + 91, n_boot=n_boot)
    mono_median_ns = max(1.0, float(mono_stats["median"]))

    summary_rows: list[dict[str, Any]] = []
    for (component, metric), vals in sorted(grouped.items()):
        arr = np.asarray(vals, dtype=np.float64)
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        med = float(np.median(arr))
        summary_rows.append(
            {
                "component": component,
                "metric": metric,
                "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
                "runs_measured": int(arr.size),
                "median_ns": med,
                "iqr_ns": float(q75 - q25),
                "mean_ns": float(np.mean(arr)),
                "min_ns": float(np.min(arr)),
                "max_ns": float(np.max(arr)),
                "ratio_vs_monolithic": float(med / mono_median_ns),
            }
        )

    # Add monolithic Python row into summary for direct comparison
    summary_rows.append(
        {
            "component": "B3_monolithic_python",
            "metric": "in_process_bell_execute_ns",
            "evidence_class": "HOST_PYTHON_REFERENCE",
            "runs_measured": int(n_episodes),
            "median_ns": mono_median_ns,
            "iqr_ns": float(mono_stats["iqr"]),
            "mean_ns": float(mono_stats["mean"]),
            "min_ns": float(min(mono_latencies_ns)),
            "max_ns": float(max(mono_latencies_ns)),
            "ratio_vs_monolithic": 1.0,
        }
    )

    e2e_qemu_vals = grouped[("app.primary", "app_qexecd_ipc_roundtrip")]
    e2e_qemu_arr = np.asarray(e2e_qemu_vals, dtype=np.float64)
    q_q75, q_q25 = np.percentile(e2e_qemu_arr, [75.0, 25.0])
    e2e_qemu_median_ns = float(np.median(e2e_qemu_arr))
    e2e_qemu_mean_ns = float(np.mean(e2e_qemu_arr))
    e2e_qemu_min_ns = float(np.min(e2e_qemu_arr))
    e2e_qemu_max_ns = float(np.max(e2e_qemu_arr))
    e2e_qemu_iqr_ns = float(q_q75 - q_q25)

    qhal_median_ns = float(np.median(grouped[("qexecd", "qhal_driver_roundtrip")]))
    sys_clock_median_ns = float(np.median(grouped[("app.primary", "syscall_roundtrip_clock_read")]))
    verify_median_ns = float(np.median(grouped[("qexecd", "zerotrust_report_verification")]))
    ratio_e2e = float(e2e_qemu_median_ns / mono_median_ns)

    # Unpaired unequal-sample comparison: n_qemu = 4 independent QEMU HPET runs vs n_python = n_episodes runs
    # Never tile/replicate the 4 QEMU runs into N=40 for paired Wilcoxon pseudoreplication.
    mw_res = mann_whitney_u_test(e2e_qemu_vals, mono_latencies_ns)
    c_delta = cliffs_delta(e2e_qemu_vals, mono_latencies_ns)
    hg_info = hedges_g_detail(e2e_qemu_vals, mono_latencies_ns)
    diff_ci = bootstrap_diff_ci_95(e2e_qemu_vals, mono_latencies_ns, seed=seed + 92, n_boot=n_boot)

    cold_ms = e2e_qemu_median_ns / 1_000_000.0
    mono_us = mono_median_ns / 1_000.0
    if ba_summary is not None:
        warm_mean_ms = ba_summary["warm_steady_state_rpc"]["after_mean_ns"] / 1_000_000.0
        warm_speedup_x = ba_summary["warm_steady_state_rpc"]["speedup_mean_x"]
        cold_speedup_x = ba_summary["cold_first_request_rpc"]["speedup_median_x"]
        wake_med_us = ba_summary["one_way_ipc_wake_cr3_switch"]["send_to_qexecd_wake_median_ns"] / 1_000.0
        neg_desc = (
            f"Honest OS overhead tradeoff (post-H1 blocking-IPC upgrade): on tiny 2-qubit Bell circuits, "
            f"QOSys native QEMU TCG cold first-request cross-process IPC + QHAL + Zero-Trust verification "
            f"({cold_ms:.3f} ms median across {len(e2e_qemu_vals)} HPET runs, {cold_speedup_x:.2f}x faster than "
            f"pre-upgrade spin-polling; warm steady-state RPC {warm_mean_ms:.3f} ms mean = {warm_speedup_x:.2f}x "
            f"speedup; {wake_med_us:.1f} us median one-way IPC wake/CR3 switch) still incurs higher wall-clock "
            f"latency than in-process B3_monolithic_python ({mono_us:.1f} us median across {n_episodes} runs), "
            f"trading single-shot micro-latency for hardware CR3 isolation, capability enforcement, and provenance."
        )
    else:
        neg_desc = (
            f"Honest OS overhead tradeoff: on tiny 2-qubit Bell circuits, QOSys native QEMU TCG "
            f"cross-process IPC + QHAL + Zero-Trust verification ({cold_ms:.3f} ms median across "
            f"{len(e2e_qemu_vals)} measured HPET runs) incurs higher wall-clock latency than in-process "
            f"B3_monolithic_python ({mono_us:.1f} us median across {n_episodes} runs), trading raw single-shot "
            f"speed for hardware CR3 isolation, capability enforcement, and report provenance."
        )

    negative_case = {
        "id": "NEG_AXIS5_qemu_overhead_tradeoff",
        "axis": "axis_5_measured_qemu_overhead",
        "description": neg_desc,
        "test": "mann_whitney_u",
        "n_qemu_runs": int(len(e2e_qemu_vals)),
        "n_monolithic_runs": int(len(mono_latencies_ns)),
        "qemu_e2e_median_ns": e2e_qemu_median_ns,
        "qemu_e2e_min_ns": e2e_qemu_min_ns,
        "qemu_e2e_max_ns": e2e_qemu_max_ns,
        "monolithic_python_median_ns": mono_median_ns,
        "monolithic_python_min_ns": float(min(mono_latencies_ns)),
        "monolithic_python_max_ns": float(max(mono_latencies_ns)),
        "overhead_ratio_vs_monolithic": ratio_e2e,
        "p_value": float(mw_res["p_value"]),
        "effect_size": float(c_delta),
        "ci_95": {"low": float(diff_ci["low"]), "high": float(diff_ci["high"])},
        "n_episodes": int(n_episodes),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fields = [
            "component", "metric", "evidence_class", "runs_measured",
            "median_ns", "iqr_ns", "mean_ns", "min_ns", "max_ns", "ratio_vs_monolithic",
        ]
        for fname in ("axis5_qemu_vs_monolithic_overhead.csv", "qemu_overhead_summary.csv"):
            with (out / fname).open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                for r in summary_rows:
                    writer.writerow({k: r[k] for k in fields})

        if ba_csv_rows:
            ba_fields = [
                "category", "component", "metric", "unit",
                "before_mean", "before_median", "after_mean", "after_median",
                "improvement_mean_x", "improvement_median_x", "evidence_class",
            ]
            with (out / "axis5_blocking_ipc_before_after.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=ba_fields)
                writer.writeheader()
                for r in ba_csv_rows:
                    writer.writerow({k: r[k] for k in ba_fields})

    out_dict: dict[str, Any] = {
        "source": "ACPI_HPET_SYS_CLOCK_READ_MEASURED_IN_QEMU_TCG",
        "g7_source_json": g7_source_json,
        "g7_source_csv": g7_source_csv,
        "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
        "frequency_hz": int(frequency_hz),
        "test": "mann_whitney_u",
        "mann_whitney_u_statistic": float(mw_res["statistic"]),
        "n_qemu_runs": int(len(e2e_qemu_vals)),
        "n_monolithic_runs": int(len(mono_latencies_ns)),
        "qemu_e2e_median_ns": e2e_qemu_median_ns,
        "qemu_e2e_iqr_ns": e2e_qemu_iqr_ns,
        "qemu_e2e_mean_ns": e2e_qemu_mean_ns,
        "qemu_e2e_min_ns": e2e_qemu_min_ns,
        "qemu_e2e_max_ns": e2e_qemu_max_ns,
        "qhal_roundtrip_median_ns": qhal_median_ns,
        "sys_clock_read_median_ns": sys_clock_median_ns,
        "zerotrust_verify_median_ns": verify_median_ns,
        "monolithic_python_median_ns": mono_median_ns,
        "monolithic_python_iqr_ns": float(mono_stats["iqr"]),
        "monolithic_python_min_ns": float(min(mono_latencies_ns)),
        "monolithic_python_max_ns": float(max(mono_latencies_ns)),
        "monolithic_python_ci95": {"low": float(mono_stats["low"]), "high": float(mono_stats["high"])},
        "ratio_vs_monolithic": ratio_e2e,
        "p_value": float(mw_res["p_value"]),
        "cliffs_delta": float(c_delta),
        "hedges_g_defined": bool(hg_info["hedges_g_defined"]),
        "hedges_g_note": str(hg_info["hedges_g_note"]),
        "effect_size": float(c_delta),
        "ci_95": {"low": float(diff_ci["low"]), "high": float(diff_ci["high"])},
        "rows": summary_rows,
        "negative_case": negative_case,
    }
    if ba_summary is not None:
        out_dict["blocking_ipc_before_vs_after"] = ba_summary
    if hg_info["hedges_g_defined"] and hg_info["hedges_g"] is not None:
        out_dict["hedges_g"] = float(hg_info["hedges_g"])
    return out_dict
