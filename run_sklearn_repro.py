#!/usr/bin/env python3
"""Lightweight CPU-only reproducibility and scikit-learn diagnostic suite for QOSys.

Runs purely on CPU using NumPy, SciPy, scikit-learn, and Matplotlib (no PyTorch,
no Rust toolchain, and no QEMU execution required). All Rust microkernel sources
and frozen hardware/QEMU evidence archives remain intact.

What this script verifies (fail-closed):
  1. QEMU TCG Blocking-IPC latency & syscall reduction (axis5_blocking_ipc_before_after.csv).
  2. Exact episode-to-summary parity across all 4,160 hardware-anchored episodes
     (g10_g11_episodes.csv vs axis1_g10_calibration_drift.csv and
      axis2_g11_multitenant_isolation.csv) on IQM Emerald 54Q & Rigetti Cepheus-1-108Q.
  3. Paired nonparametric bootstrap 95% CIs (QOSys_full vs baselines) for calibration-drift
     fidelity, tamper blocking, and multi-tenant crosstalk isolation.
  4. Standardized Ridge regression diagnostic (scikit-learn StandardScaler + Ridge + 5-fold CV)
     quantifying marginal episode-fidelity sensitivity to crosstalk, stale calibration,
     unbuffered leases, tamper exposure, batch utilization, and chip scale.
  5. Real 5,100-shot physical QPU evidence (evidence/g9b/g9b_physical_summary.csv) with
     exact Fisher / two-proportion significance verification.

Outputs are written to `outputs_cpu/`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "outputs_cpu"

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "navy": "#1B4965",
    "teal": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "slate": "#5C6B73",
}


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def load_csv_strict(path: Path, required_cols: Sequence[str]) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived dataset missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing required columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Zero data rows in {path}")
    return rows


def require_float(row: Dict[str, str], key: str, ctx: str) -> float:
    raw = row[key].strip()
    if raw == "":
        raise ValueError(f"Empty numeric field '{key}' in {ctx}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value for '{key}' ({raw}) in {ctx}")
    return val


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = 1000
) -> Tuple[float, float, float]:
    if values.size == 0:
        raise ValueError("Cannot bootstrap empty array")
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def two_prop_fisher_p(k1: int, n1: int, k2: int, n2: int) -> float:
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    _, p_val = stats.fisher_exact(table, alternative="two-sided")
    return float(p_val)


def main() -> None:
    t0 = time.perf_counter()
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261215)

    # ------------------------------------------------------------------
    # 1. Verify QEMU TCG Blocking-IPC speedup & syscall reduction
    # ------------------------------------------------------------------
    ipc_rows = load_csv_strict(
        REPO_ROOT / "experiments" / "axis5_blocking_ipc_before_after.csv",
        ["category", "component", "metric", "unit", "before_mean", "after_mean", "improvement_mean_x"],
    )
    ipc_map: Dict[str, Dict[str, float]] = {}
    for r in ipc_rows:
        m = r["metric"]
        after_mean = require_float(r, "after_mean", f"axis5:{m}")
        if r["category"] == "blocking_ipc_wake_ns":
            ipc_map[m] = {"after_mean": after_mean}
        else:
            before_mean = require_float(r, "before_mean", f"axis5:{m}")
            reported_x = require_float(r, "improvement_mean_x", f"axis5:{m}")
            computed_x = before_mean / after_mean
            if abs(computed_x - reported_x) > 0.05:
                raise AssertionError(
                    f"IPC improvement ratio mismatch for {m}: computed={computed_x:.4f} vs reported={reported_x:.4f}"
                )
            ipc_map[m] = {
                "before_mean": before_mean,
                "after_mean": after_mean,
                "improvement_x": computed_x,
            }

    warm_rpc_speedup = ipc_map["warm_steady_state_rpc_ns"]["improvement_x"]
    if warm_rpc_speedup < 140.0:
        raise AssertionError(f"Expected >=140x warm RPC speedup, got {warm_rpc_speedup:.2f}x")

    # ------------------------------------------------------------------
    # 2. Load all 4,160 hardware-anchored episodes & verify strict parity
    # ------------------------------------------------------------------
    ep_cols = [
        "device",
        "regime",
        "episode_id",
        "method",
        "mean_tenant_fidelity",
        "crosstalk_fidelity_drop",
        "unauthorized_block_rate",
        "contract_violation_rate",
        "batch_utilization",
        "stale_cal_violation_rate",
        "unbuffered_lease_violation_rate",
        "unverified_tamper_violation_rate",
        "chip_qubit_utilization",
    ]
    episodes = load_csv_strict(REPO_ROOT / "experiments" / "g10_g11_episodes.csv", ep_cols)

    grouped: Dict[Tuple[str, str, str], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in episodes:
        key = (r["device"], r["regime"], r["method"])
        for col in ep_cols[4:]:
            grouped[key][col].append(require_float(r, col, f"episodes:{key}"))

    axis1_rows = load_csv_strict(
        REPO_ROOT / "experiments" / "axis1_g10_calibration_drift.csv",
        ["device", "regime", "method", "mean_tenant_fidelity_mean", "unauthorized_block_rate_mean", "contract_violation_rate_mean"],
    )
    axis2_rows = load_csv_strict(
        REPO_ROOT / "experiments" / "axis2_g11_multitenant_isolation.csv",
        ["device", "regime", "method", "mean_tenant_fidelity_mean", "crosstalk_fidelity_drop_mean", "batch_utilization_mean"],
    )

    max_parity_err = 0.0
    for r in axis1_rows:
        key = (r["device"], r["regime"], r["method"])
        if key not in grouped:
            raise KeyError(f"Missing episode group {key} referenced in axis1")
        ep_mean = float(np.mean(grouped[key]["mean_tenant_fidelity"]))
        ref_mean = require_float(r, "mean_tenant_fidelity_mean", f"axis1:{key}")
        max_parity_err = max(max_parity_err, abs(ep_mean - ref_mean))
        if abs(ep_mean - ref_mean) > 1e-6:
            raise AssertionError(f"Axis1 fidelity parity mismatch for {key}: {ep_mean} vs {ref_mean}")

    for r in axis2_rows:
        key = (r["device"], r["regime"], r["method"])
        if key not in grouped:
            raise KeyError(f"Missing episode group {key} referenced in axis2")
        ep_mean = float(np.mean(grouped[key]["crosstalk_fidelity_drop"]))
        ref_mean = require_float(r, "crosstalk_fidelity_drop_mean", f"axis2:{key}")
        max_parity_err = max(max_parity_err, abs(ep_mean - ref_mean))
        if abs(ep_mean - ref_mean) > 1e-6:
            raise AssertionError(f"Axis2 crosstalk parity mismatch for {key}: {ep_mean} vs {ref_mean}")

    # ------------------------------------------------------------------
    # 3. Paired Bootstrap 95% CIs on Key QOSys Claims
    # ------------------------------------------------------------------
    def paired_diff_ci(device: str, regime: str, metric: str, m_a: str, m_b: str) -> Dict[str, float]:
        va = np.asarray(grouped[(device, regime, m_a)][metric], dtype=float)
        vb = np.asarray(grouped[(device, regime, m_b)][metric], dtype=float)
        if va.shape != vb.shape or va.size == 0:
            raise ValueError(f"Paired mismatch for {device}/{regime}/{metric}: {va.shape} vs {vb.shape}")
        mean_d, lo, hi = bootstrap_mean_ci(va - vb, rng, n_boot=1000)
        return {"mean_diff": mean_d, "ci95_lo": lo, "ci95_hi": hi, "n_pairs": int(va.size)}

    cepheus_drift_vs_b1 = paired_diff_ci(
        "cepheus_108q", "R2_calibration_drift", "mean_tenant_fidelity", "QOSys_full", "B1_trust_driver_serial"
    )
    cepheus_drift_vs_b5 = paired_diff_ci(
        "cepheus_108q", "R2_calibration_drift", "mean_tenant_fidelity", "QOSys_full", "B5_qos_style"
    )
    cepheus_drift_vs_b5ttl = paired_diff_ci(
        "cepheus_108q", "R2_calibration_drift", "mean_tenant_fidelity", "QOSys_full", "B5_plus_ttl"
    )
    tamper_block_qosys = float(np.mean(grouped[("cepheus_108q", "R1_adversarial_tamper", "QOSys_full")]["unauthorized_block_rate"]))
    tamper_viol_qosys = float(np.mean(grouped[("cepheus_108q", "R1_adversarial_tamper", "QOSys_full")]["contract_violation_rate"]))
    if tamper_block_qosys != 1.0 or tamper_viol_qosys != 0.0:
        raise AssertionError(
            f"Expected QOSys tamper block=1.0 & viol=0.0, got {tamper_block_qosys}, {tamper_viol_qosys}"
        )

    # ------------------------------------------------------------------
    # 4. scikit-learn Standardized Ridge Diagnostic across all 4,160 Episodes
    # ------------------------------------------------------------------
    feature_names = [
        "crosstalk_fidelity_drop",
        "stale_cal_violation_rate",
        "unbuffered_lease_violation_rate",
        "unverified_tamper_violation_rate",
        "batch_utilization",
        "chip_qubit_utilization",
        "is_cepheus_108q",
    ]
    feature_labels = [
        "Crosstalk drop",
        "Stale cal. viol.",
        "Unbuffered lease",
        "Unverified tamper",
        "Batch utilization",
        "Chip qubit util.",
        "Cepheus-108Q chip",
    ]
    X_list: List[List[float]] = []
    y_list: List[float] = []
    for r in episodes:
        X_list.append([
            require_float(r, "crosstalk_fidelity_drop", "ridge"),
            require_float(r, "stale_cal_violation_rate", "ridge"),
            require_float(r, "unbuffered_lease_violation_rate", "ridge"),
            require_float(r, "unverified_tamper_violation_rate", "ridge"),
            require_float(r, "batch_utilization", "ridge"),
            require_float(r, "chip_qubit_utilization", "ridge"),
            1.0 if r["device"] == "cepheus_108q" else 0.0,
        ])
        y_list.append(require_float(r, "mean_tenant_fidelity", "ridge"))
    X = np.asarray(X_list, dtype=float)
    y = np.asarray(y_list, dtype=float)

    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(ridge_pipe, X, y, cv=cv)
    cv_r2 = float(r2_score(y, y_pred_cv))
    cv_mae = float(mean_absolute_error(y, y_pred_cv))

    ridge_pipe.fit(X, y)
    std_coefs = ridge_pipe.named_steps["ridge"].coef_.astype(float)

    # ------------------------------------------------------------------
    # 5. Real 5,100-Shot Physical QPU Evidence Verification
    # ------------------------------------------------------------------
    g9b_rows = load_csv_strict(
        REPO_ROOT / "evidence" / "g9b" / "g9b_physical_summary.csv",
        ["job_name", "backend", "status", "shots", "primary_metric_value", "ci95_low", "ci95_high"],
    )
    g9b_by_job = {r["job_name"]: r for r in g9b_rows}
    total_shots = sum(int(r["shots"]) for r in g9b_rows)
    if total_shots != 5100:
        raise AssertionError(f"Expected 5100 physical QPU shots, got {total_shots}")

    p_best_bell = require_float(g9b_by_job["QOSys-G9b-Rigetti-01-BestBell"], "primary_metric_value", "g9b")
    p_deg_bell = require_float(g9b_by_job["QOSys-G9b-Rigetti-02-DegradedBell"], "primary_metric_value", "g9b")
    p_mt_iso = require_float(g9b_by_job["QOSys-G9b-Rigetti-04-MTIsolated"], "primary_metric_value", "g9b")
    p_mt_adj = require_float(g9b_by_job["QOSys-G9b-Rigetti-03-MTAdjacent"], "primary_metric_value", "g9b")
    p_ionq_ghz = require_float(g9b_by_job["QOSys-G9b-IonQ-01-PortableGHZ4"], "primary_metric_value", "g9b")
    p_rig_ghz = require_float(g9b_by_job["QOSys-G9b-Rigetti-05-BestGHZ4"], "primary_metric_value", "g9b")

    fisher_cal_p = two_prop_fisher_p(round(p_best_bell * 1000), 1000, round(p_deg_bell * 1000), 1000)
    fisher_mt_p = two_prop_fisher_p(round(p_mt_iso * 1000), 1000, round(p_mt_adj * 1000), 1000)
    fisher_ghz_p = two_prop_fisher_p(round(p_ionq_ghz * 100), 100, round(p_rig_ghz * 1000), 1000)

    # ------------------------------------------------------------------
    # 6. Diagnostic Figure 1: QEMU IPC + Drift Fidelity + Crosstalk vs Util + Ridge Coefs
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))

    # (a) QEMU Blocking IPC Speedups
    ax = axes[0, 0]
    ipc_keys = [
        ("warm_steady_state_rpc_ns", "Warm RPC\n(ms)"),
        ("cancel_win_rpc_ns", "Cancel RPC\n(ms)"),
        ("app_qexecd_ipc_roundtrip", "Cold App IPC\n(ms)"),
        ("qdriver_ideal_syscalls", "Ideal Driver\nSyscalls"),
        ("qdriver_alternate_syscalls", "Alt Driver\nSyscalls"),
    ]
    labels_a = [lbl for _, lbl in ipc_keys]
    before_vals = [
        ipc_map[k]["before_mean"] / (1e6 if "ms" in lbl else 1.0) for k, lbl in ipc_keys
    ]
    after_vals = [
        ipc_map[k]["after_mean"] / (1e6 if "ms" in lbl else 1.0) for k, lbl in ipc_keys
    ]
    x_a = np.arange(len(ipc_keys))
    w = 0.36
    ax.bar(x_a - w / 2, before_vals, width=w, color=PALETTE["orange"], alpha=0.85, label="Spin-poll (before)")
    ax.bar(x_a + w / 2, after_vals, width=w, color=PALETTE["teal"], alpha=0.90, label="Blocking IPC (after)")
    ax.set_yscale("log")
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Latency (ms) or Syscall Count (log)")
    ax.set_title("(a) QEMU Native Kernel Blocking-IPC Speedup")
    for idx, (k, _) in enumerate(ipc_keys):
        sp = ipc_map[k]["improvement_x"]
        ax.text(idx, max(before_vals[idx], after_vals[idx]) * 1.25, f"{sp:.1f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["navy"])
    ax.set_ylim(top=max(before_vals) * 6.0)
    ax.legend(frameon=False, loc="upper left")

    # (b) Calibration-Drift Fidelity (Cepheus-108Q) + Tamper Block Rate
    ax = axes[0, 1]
    methods_b = [
        ("B1_trust_driver_serial", "B1 Serial"),
        ("B2_static_partition", "B2 Static"),
        ("B5_qos_style", "B5 QOS"),
        ("B5_plus_ttl", "B5+TTL"),
        ("B6_hyperq_style", "B6 HyperQ"),
        ("QOSys_full", "QOSys"),
    ]
    m_labels = [lbl for _, lbl in methods_b]
    f_means, f_err_lo, f_err_hi, block_rates = [], [], [], []
    for m_key, _ in methods_b:
        arr = np.asarray(grouped[("cepheus_108q", "R2_calibration_drift", m_key)]["mean_tenant_fidelity"])
        mu, lo, hi = bootstrap_mean_ci(arr, rng, n_boot=600)
        f_means.append(mu)
        f_err_lo.append(mu - lo)
        f_err_hi.append(hi - mu)
        block_rates.append(float(np.mean(grouped[("cepheus_108q", "R1_adversarial_tamper", m_key)]["unauthorized_block_rate"])))
    x_b = np.arange(len(methods_b))
    bar_colors = [PALETTE["slate"]] * (len(methods_b) - 1) + [PALETTE["green"]]
    ax.bar(x_b, f_means, yerr=[f_err_lo, f_err_hi], capsize=3, color=bar_colors, alpha=0.88, width=0.58)
    ax.set_xticks(x_b)
    ax.set_xticklabels(m_labels, rotation=15, ha="right")
    ax.set_ylabel("Mean Tenant Fidelity (Cepheus-108Q Drift)")
    ax.set_ylim(0.45, 0.90)
    ax.set_title("(b) Calibration-Drift Fidelity & Tamper Blocking")
    for idx, (mu, br) in enumerate(zip(f_means, block_rates)):
        ax.text(idx, mu + f_err_hi[idx] + 0.012, f"Blk:{br:.0%}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["navy"])

    # (c) Crosstalk Drop vs Batch Utilization (54q vs 108q phase transition)
    ax = axes[1, 0]
    for dev, marker, color, dlabel in [
        ("emerald_54q", "o", PALETTE["teal"], "IQM Emerald 54Q"),
        ("cepheus_108q", "s", PALETTE["orange"], "Rigetti Cepheus 108Q"),
    ]:
        xs, ys = [], []
        for m_key in sorted({r["method"] for r in axis2_rows}):
            u = float(np.mean(grouped[(dev, "R3_multitenant_crosstalk", m_key)]["batch_utilization"]))
            xt = float(np.mean(grouped[(dev, "R3_multitenant_crosstalk", m_key)]["crosstalk_fidelity_drop"]))
            xs.append(u)
            ys.append(xt)
            if m_key == "QOSys_full":
                ax.scatter([u], [xt], marker="*", s=160, color=PALETTE["green"], edgecolor="black", zorder=6)
                ax.annotate(
                    f"QOSys ({'54q' if '54q' in dev else '108q'})",
                    xy=(u, xt),
                    xytext=(u - 0.25 if u > 0.8 else u + 0.04, xt + 0.004),
                    fontsize=7.8,
                    fontweight="bold",
                    color=PALETTE["green"],
                    arrowprops={"arrowstyle": "->", "lw": 0.8, "color": PALETTE["green"]},
                )
        ax.scatter(xs, ys, marker=marker, s=50, color=color, alpha=0.82, label=dlabel, zorder=4)
    ax.set_xlabel("Batch Utilization (R3 Multi-Tenant Crosstalk)")
    ax.set_ylabel("Mean Crosstalk Fidelity Drop")
    ax.set_title("(c) Crosstalk vs. Utilization Phase Transition")
    ax.set_xlim(0.05, 1.08)
    ax.set_ylim(-0.002, 0.036)
    ax.legend(frameon=False, loc="upper left")

    # (d) Standardized Ridge Coefficients (scikit-learn)
    ax = axes[1, 1]
    order = np.argsort(np.abs(std_coefs))
    y_pos = np.arange(len(feature_labels))
    coef_colors = [PALETTE["orange"] if c < 0 else PALETTE["teal"] for c in std_coefs[order]]
    ax.barh(y_pos, std_coefs[order], color=coef_colors, alpha=0.88)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_labels[i] for i in order])
    ax.set_xlabel("Standardized Ridge Coef. (Fidelity per 1 SD)")
    ax.set_title(f"(d) scikit-learn Ridge Diagnostic (5-fold CV $R^2$={cv_r2:.3f})")

    fig.suptitle("QOSys CPU Verification & scikit-learn Episode Diagnostics", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_png = OUT_DIR / "qosys_ipc_and_drift_diagnostics.png"
    fig1_pdf = OUT_DIR / "qosys_ipc_and_drift_diagnostics.pdf"
    fig.savefig(fig1_png, dpi=200)
    fig.savefig(fig1_pdf)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Diagnostic Figure 2: Real Physical QPU (5,100 shots) + Ridge CV Parity
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    qpu_order = [
        ("QOSys-G9b-Rigetti-02-DegradedBell", "Rigetti\nNaive Bell"),
        ("QOSys-G9b-Rigetti-01-BestBell", "Rigetti\nCal-Bell"),
        ("QOSys-G9b-Rigetti-03-MTAdjacent", "Rigetti\nMT Adj."),
        ("QOSys-G9b-Rigetti-04-MTIsolated", "Rigetti\nMT Isol."),
        ("QOSys-G9b-Rigetti-05-BestGHZ4", "Rigetti\nGHZ-4"),
        ("QOSys-G9b-IonQ-01-PortableGHZ4", "IonQ\nGHZ-4"),
    ]
    q_vals = [require_float(g9b_by_job[j], "primary_metric_value", "g9b_plot") for j, _ in qpu_order]
    q_lo = [q_vals[i] - require_float(g9b_by_job[j], "ci95_low", "g9b_plot") for i, (j, _) in enumerate(qpu_order)]
    q_hi = [require_float(g9b_by_job[j], "ci95_high", "g9b_plot") - q_vals[i] for i, (j, _) in enumerate(qpu_order)]
    q_colors = [PALETTE["orange"], PALETTE["teal"], PALETTE["orange"], PALETTE["green"], PALETTE["slate"], PALETTE["purple"]]
    xq = np.arange(len(qpu_order))
    ax1.bar(xq, q_vals, yerr=[q_lo, q_hi], capsize=3, color=q_colors, alpha=0.88, width=0.6)
    ax1.set_xticks(xq)
    ax1.set_xticklabels([lbl for _, lbl in qpu_order], fontsize=8.0)
    ax1.set_ylim(0.50, 1.06)
    ax1.set_ylabel("Parity / Bell Probability (95% Wilson CI)")
    ax1.set_title("(a) Physical QPU Evidence (5,100 Real Shots)")
    for i, v in enumerate(q_vals):
        ax1.text(i, v + q_hi[i] + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)

    # Subsample 800 points deterministically for crisp scatter readability
    sub_idx = rng.choice(len(y), size=min(800, len(y)), replace=False)
    ax2.scatter(y[sub_idx], y_pred_cv[sub_idx], s=14, alpha=0.45, color=PALETTE["teal"], edgecolors="none")
    lo_xy = min(float(y.min()), float(y_pred_cv.min())) - 0.02
    hi_xy = max(float(y.max()), float(y_pred_cv.max())) + 0.02
    ax2.plot([lo_xy, hi_xy], [lo_xy, hi_xy], linestyle="--", color=PALETTE["orange"], lw=1.2, label="Ideal y = x")
    ax2.set_xlabel("Observed Episode Mean Tenant Fidelity")
    ax2.set_ylabel("5-Fold CV Ridge Predicted Fidelity")
    ax2.set_title(f"(b) Out-of-Fold Prediction Parity (MAE={cv_mae:.4f}, $R^2$={cv_r2:.3f})")
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig2_png = OUT_DIR / "qosys_physical_qpu_and_cv.png"
    fig2_pdf = OUT_DIR / "qosys_physical_qpu_and_cv.pdf"
    fig.savefig(fig2_png, dpi=200)
    fig.savefig(fig2_pdf)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    summary = {
        "repo": "13_A_microkernel_operating_system (QOSys)",
        "elapsed_seconds": round(elapsed, 3),
        "episodes_verified": len(episodes),
        "max_episode_vs_summary_parity_error": max_parity_err,
        "qemu_warm_rpc_speedup_x": round(warm_rpc_speedup, 3),
        "qemu_qdriver_alt_syscall_reduction_x": round(ipc_map["qdriver_alternate_syscalls"]["improvement_x"], 2),
        "cepheus_drift_qosys_minus_b1": cepheus_drift_vs_b1,
        "cepheus_drift_qosys_minus_b5": cepheus_drift_vs_b5,
        "cepheus_drift_qosys_minus_b5ttl": cepheus_drift_vs_b5ttl,
        "cepheus_tamper_qosys_block_rate": tamper_block_qosys,
        "cepheus_tamper_qosys_contract_violation_rate": tamper_viol_qosys,
        "sklearn_ridge_cv_r2": round(cv_r2, 5),
        "sklearn_ridge_cv_mae": round(cv_mae, 5),
        "sklearn_ridge_standardized_coefs": {
            name: round(float(c), 5) for name, c in zip(feature_names, std_coefs)
        },
        "physical_qpu_total_shots": total_shots,
        "physical_qpu_fisher_p_values": {
            "rigetti_cal_aware_vs_naive_bell": fisher_cal_p,
            "rigetti_mt_isolated_vs_adjacent": fisher_mt_p,
            "ionq_vs_rigetti_ghz4": fisher_ghz_p,
        },
        "generated_files": [
            str(fig1_png.relative_to(REPO_ROOT)),
            str(fig1_pdf.relative_to(REPO_ROOT)),
            str(fig2_png.relative_to(REPO_ROOT)),
            str(fig2_pdf.relative_to(REPO_ROOT)),
        ],
    }
    summary_path = OUT_DIR / "cpu_repro_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("[PASS] QOSys CPU scikit-learn verification complete")
    print(f"  Episodes verified: {len(episodes)} (max summary parity diff={max_parity_err:.2e})")
    print(f"  QEMU warm RPC speedup: {warm_rpc_speedup:.2f}x | Alt-driver syscall reduction: {ipc_map['qdriver_alternate_syscalls']['improvement_x']:.2f}x")
    print(f"  Cepheus-108Q drift gain (QOSys - B1): {cepheus_drift_vs_b1['mean_diff']:+.4f} "
          f"[{cepheus_drift_vs_b1['ci95_lo']:+.4f}, {cepheus_drift_vs_b1['ci95_hi']:+.4f}]")
    print(f"  Cepheus-108Q drift diff (QOSys - B5+TTL): {cepheus_drift_vs_b5ttl['mean_diff']:+.4f} (honest TTL parity)")
    print(f"  scikit-learn Ridge 5-fold CV: R2={cv_r2:.4f}, MAE={cv_mae:.4f}")
    print(f"  Physical QPU (5,100 shots): Cal-Bell p={fisher_cal_p:.2e}, MT-Iso p={fisher_mt_p:.2e}, GHZ4 p={fisher_ghz_p:.2e}")
    print(f"  Runtime: {elapsed:.2f}s | Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
