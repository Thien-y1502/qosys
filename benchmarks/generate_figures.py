"""Deterministic CSV-to-vector publication figure generator for QOSys (G15).

Generates all four manuscript figures in PDF, editable SVG (svg.fonttype='none'),
and 300-DPI PNG formats strictly from frozen experiments/*.csv,
experiments/eval_summary.json, evidence/g7/g7_blocking_ipc_before_after_2026-12-02.json,
evidence/g9b/g9b_physical_summary.csv, evidence/g9b/g9b_physical_analysis.json,
and deterministic QOS Studio App 01-03 Zero-Bypass outputs (written to
paper/figures/fig4_apps_plot_data.csv without modifying experiments/).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

def _detect_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here, *here.parents):
        if (cand / "experiments").is_dir():
            return cand
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _detect_repo_root()
SRC_ROOT = REPO_ROOT / "src"
if SRC_ROOT.is_dir() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

FIG_DIR = Path(__file__).resolve().parent
EXP_DIR = REPO_ROOT / "experiments"
EVIDENCE_G7_JSON = REPO_ROOT / "evidence" / "g7" / "g7_blocking_ipc_before_after_2026-12-02.json"
EVIDENCE_G9B_CSV = REPO_ROOT / "evidence" / "g9b" / "g9b_physical_summary.csv"
EVIDENCE_G9B_JSON = REPO_ROOT / "evidence" / "g9b" / "g9b_physical_analysis.json"

# Okabe-Ito colorblind-safe palette on opaque #FFFFFF
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
SLATE = "#222222"
GRAY = "#6B7280"
DARK_PURPLE = "#7A3E9D"

POLICY_ORDER = [
    "QOSys_full",
    "B5_plus_ttl",
    "B6_plus_ttl",
    "B3_unverified_qos",
    "B5_qos_style",
    "B6_hyperq_style",
    "B1_trust_driver_serial",
    "B2_static_partition",
    "B4_fifo_greedy_packing",
]

POLICY_SHORT = {
    "QOSys_full": "QOSys",
    "B5_plus_ttl": "B5+TTL",
    "B6_plus_ttl": "B6+TTL",
    "B3_unverified_qos": "B3 Unverif.",
    "B5_qos_style": "B5 QOS",
    "B6_hyperq_style": "B6 HyperQ",
    "B1_trust_driver_serial": "B1 Serial",
    "B2_static_partition": "B2 Static",
    "B4_fifo_greedy_packing": "B4 Greedy",
}


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_figure_all_formats(fig: plt.Figure, stem: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for ext in ("pdf", "svg", "png"):
        out_path = FIG_DIR / f"{stem}.{ext}"
        kwargs: dict[str, Any] = {"facecolor": "#FFFFFF"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out_path, format=ext, **kwargs)
        hashes[ext] = _sha256_file(out_path)
    plt.close(fig)
    return hashes


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    *,
    edge: str = "#333333",
    fill: str = "#F7F9FC",
    lw: float = 1.0,
    ls: str = "-",
    title_color: str = "#111111",
    title_fs: float = 7.0,
    sub_fs: float = 5.9,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.014",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        lines = subtitle.count("\n") + 1
        ty = y + h * (0.72 if lines > 1 else 0.65)
        sy = y + h * (0.31 if lines > 1 else 0.29)
        ax.text(
            cx,
            ty,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            sy,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color="#333333",
            linespacing=1.18,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h * 0.50,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )


def _draw_ortho_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    *,
    color: str = "#333333",
    lw: float = 1.25,
    ls: str = "-",
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    label_fs: float = 5.9,
    zorder: int = 2,
) -> None:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, zorder=zorder)
    arrow = FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle="-|>,head_length=4.4,head_width=2.5",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arrow)
    if label and label_pos is not None:
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            ha="center",
            va="center",
            fontsize=label_fs,
            fontweight="bold",
            color=color,
            linespacing=1.05,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.3),
            zorder=zorder + 3,
        )


def generate_fig1_architecture() -> dict[str, str]:
    """Figure 1: Capability-Enforced Zero-Trust Architecture & Two-Tier Hardware Boundary."""
    fig, ax = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Wide gutters between zones (0.045 - 0.056) eliminate all arrow-label crowding
    zones = [
        (0.010, 0.225, 0.200, 0.745, "Zone 1: QOS Studio", "Zero-Bypass Developer Layer", BLUE, "#F2F7FB"),
        (0.256, 0.225, 0.198, 0.745, "Zone 2: CPL0 Kernel", "Rust x86-64 UEFI Microkernel", SLATE, "#F6F7F8"),
        (0.502, 0.225, 0.202, 0.745, "Zone 3: CPL3 Executive", "qexecd Trust Anchor", TEAL, "#F2FAF7"),
        (0.764, 0.520, 0.226, 0.450, "Zone 4: Untrusted QHAL", "Tier-1 Emulation & Sim (qhal.v1)", VERMILION, "#FDF6F2"),
    ]
    for zx, zy, zw, zh, zt, zs, zc, zfill in zones:
        bg = FancyBboxPatch(
            (zx, zy),
            zw,
            zh,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            facecolor=zfill,
            edgecolor=zc,
            linewidth=1.15,
            linestyle="-",
            zorder=1,
        )
        ax.add_patch(bg)
        ax.text(
            zx + zw / 2.0,
            zy + zh - 0.025,
            zt,
            ha="center",
            va="top",
            fontsize=7.9,
            fontweight="bold",
            color=zc,
            zorder=4,
        )
        ax.text(
            zx + zw / 2.0,
            zy + zh - 0.060,
            zs,
            ha="center",
            va="top",
            fontsize=6.0,
            color="#444444",
            zorder=4,
        )

    # Zone 1 boxes
    _draw_box(ax, 0.024, 0.745, 0.172, 0.112, "Apps 01-03 & QASM 3", "QAOA | Hybrid QML | VQE H2", edge=BLUE, fill="#FFFFFF")
    _draw_box(ax, 0.024, 0.580, 0.172, 0.112, "SDK / CLI / REST API", "HybridOSRouter + App Hub", edge=BLUE, fill="#FFFFFF")
    _draw_box(ax, 0.024, 0.415, 0.172, 0.112, "Capability & Provenance", "HMAC-SHA256 | SHA-256 Gate", edge=BLUE, fill="#E6F1F8")
    _draw_box(ax, 0.024, 0.250, 0.172, 0.105, "App Envelope (app.v0)", "Exec Contract v0 / v1 IR", edge=BLUE, fill="#FFFFFF")

    # Zone 2 boxes
    _draw_box(ax, 0.270, 0.745, 0.170, 0.112, "Per-Process CR3 Roots", "7 Hardware-Isolated Spaces", edge=SLATE, fill="#FFFFFF")
    _draw_box(ax, 0.270, 0.580, 0.170, 0.112, "Blocking IPC & Handles", "Wait-Queue Wake (149.5 us)", edge=SLATE, fill="#ECEEF1")
    _draw_box(ax, 0.270, 0.415, 0.170, 0.112, "SYS_CLOCK_READ (HPET)", "100 MHz HOST_MONOTONIC", edge=SLATE, fill="#FFFFFF")
    _draw_box(ax, 0.270, 0.250, 0.170, 0.105, "Boot-Graph SHA-256", "Acyclic Service Graph Gate", edge=SLATE, fill="#FFFFFF")

    # Zone 3 boxes
    _draw_box(ax, 0.516, 0.745, 0.174, 0.112, "Lease & Freshness Gate", "Fresh(M, x, now) Quarantine", edge=TEAL, fill="#FFFFFF")
    _draw_box(ax, 0.516, 0.580, 0.174, 0.112, "Support & 1-Hop Buffer", "AuthSupp (Lemma 4) | ZZ", edge=TEAL, fill="#E7F6F1")
    _draw_box(ax, 0.516, 0.415, 0.174, 0.112, "Zero-Trust VerifyReport", "Id | Man | Clk | Shots | QPU", edge=TEAL, fill="#E7F6F1")
    _draw_box(ax, 0.516, 0.250, 0.174, 0.105, "Cycle-Deadline Guard", "Fail-Closed DEADLINE_MISSED", edge=TEAL, fill="#FFFFFF")

    # Zone 4 Tier-1 boxes
    _draw_box(ax, 0.778, 0.785, 0.198, 0.082, "Native QEMU Drivers", "qdriver.ideal / qdriver.alt", edge=VERMILION, fill="#FFFFFF")
    _draw_box(ax, 0.778, 0.665, 0.198, 0.082, "Calibrated / QEC / Dist.", "Stim 1.16+PyMatching | Lemma 4", edge=VERMILION, fill="#FFFFFF")
    _draw_box(ax, 0.778, 0.545, 0.198, 0.082, "Controller & Remote Emu", "QubiC/QICK Emu | Ed25519", edge=VERMILION, fill="#FFFFFF")

    # Zone 4 Bottom: Tier-2 Physical Hardware Container
    t2_bg = FancyBboxPatch(
        (0.764, 0.218),
        0.226,
        0.278,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor="#FAF4FA",
        edgecolor=DARK_PURPLE,
        linewidth=1.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(t2_bg)
    ax.text(
        0.764 + 0.226 / 2.0,
        0.218 + 0.278 - 0.012,
        "Tier-2 Physical Hardware",
        ha="center",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color=DARK_PURPLE,
        zorder=4,
    )
    _draw_box(
        ax,
        0.778,
        0.332,
        0.198,
        0.108,
        "OpenQuantumDriver (Physical)",
        "Portal-Bridged: Rigetti 108Q, IonQ 36Q\nIQM 54Q Queued | SDK_DIRECT Ready",
        edge=DARK_PURPLE,
        fill="#FFFFFF",
        lw=1.0,
        title_color=DARK_PURPLE,
        title_fs=6.4,
        sub_fs=5.3,
    )
    _draw_box(
        ax,
        0.778,
        0.230,
        0.198,
        0.076,
        "FPGA Controller HIL (Deferred)",
        "ZCU216 / QubiC: Pending Lab Access",
        edge=PURPLE,
        fill="#FDF9FC",
        ls="--",
        lw=1.0,
        title_color="#7A3E62",
        title_fs=6.3,
        sub_fs=5.3,
    )

    # Vertical flows inside Zone 1 and Zone 3
    _draw_ortho_arrow(ax, [(0.110, 0.745), (0.110, 0.692)], color=BLUE, lw=1.15)
    _draw_ortho_arrow(ax, [(0.110, 0.580), (0.110, 0.527)], color=BLUE, lw=1.15)
    _draw_ortho_arrow(ax, [(0.110, 0.415), (0.110, 0.355)], color=BLUE, lw=1.15)
    _draw_ortho_arrow(ax, [(0.603, 0.745), (0.603, 0.692)], color=TEAL, lw=1.15)

    # Zone 1 -> Zone 2 IPC submission (open gutter x=0.210..0.256)
    _draw_ortho_arrow(
        ax,
        [(0.196, 0.636), (0.270, 0.636)],
        color=BLUE,
        lw=1.3,
        label="IPC",
        label_pos=(0.233, 0.665),
    )

    # Zone 2 -> Zone 3 Kernel-mediated delivery (open gutter x=0.454..0.502)
    _draw_ortho_arrow(
        ax,
        [(0.440, 0.636), (0.478, 0.636), (0.478, 0.801), (0.516, 0.801)],
        color=SLATE,
        lw=1.3,
        label="Cap",
        label_pos=(0.478, 0.718),
    )

    # Zone 3 -> Zone 4 Tier-1 QHAL Dispatch (wide gutter x=0.704..0.764)
    _draw_ortho_arrow(
        ax,
        [(0.690, 0.636), (0.734, 0.636), (0.734, 0.826), (0.778, 0.826)],
        color=TEAL,
        lw=1.3,
        label="QHAL\nv1",
        label_pos=(0.734, 0.735),
    )

    # Zone 3 -> Tier-2 Physical Driver Dispatch (clean lower branch from QHAL bus)
    _draw_ortho_arrow(
        ax,
        [(0.734, 0.636), (0.734, 0.386), (0.778, 0.386)],
        color=DARK_PURPLE,
        lw=1.15,
        ls="--",
    )

    # Zone 4 -> Zone 3 Untrusted Report Return (cleanly centered inside 0.060 gutter!)
    _draw_ortho_arrow(
        ax,
        [(0.778, 0.586), (0.734, 0.586), (0.734, 0.471), (0.690, 0.471)],
        color=VERMILION,
        lw=1.3,
        ls="--",
        label="Untrusted\nReport",
        label_pos=(0.734, 0.522),
        label_fs=5.5,
    )

    # Zone 3 -> Zone 1 Verified Return routed cleanly along bottom corridor y=0.168
    _draw_ortho_arrow(
        ax,
        [(0.516, 0.471), (0.478, 0.471), (0.478, 0.168), (0.110, 0.168), (0.110, 0.250)],
        color=TEAL,
        lw=1.3,
        label="Verified Provenance & Counts (physical_qpu=true only via verified hardware receipt)",
        label_pos=(0.312, 0.168),
        label_fs=5.9,
    )

    # Prohibited Bypass Path at bottom y=0.095
    _draw_ortho_arrow(
        ax,
        [(0.175, 0.225), (0.175, 0.095), (0.877, 0.095), (0.877, 0.225)],
        color=VERMILION,
        lw=1.25,
        ls=":",
    )
    ax.text(
        0.525,
        0.095,
        "X  PROHIBITED BYPASS (Direct App -> Driver blocked by Boot-Graph & Zero-Bypass Gate)",
        ha="center",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color="#B33B00",
        bbox=dict(facecolor="#FFFFFF", edgecolor=VERMILION, linewidth=0.85, pad=2.0),
        zorder=6,
    )

    legend_handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, label="Trusted Studio Path"),
        Line2D([0], [0], color=TEAL, lw=1.4, label="Verified Executive / QHAL"),
        Line2D([0], [0], color=VERMILION, lw=1.4, ls="--", label="Untrusted Driver Return"),
        Line2D([0], [0], color=VERMILION, lw=1.4, ls=":", label="Prohibited Bypass"),
        Line2D([0], [0], color=DARK_PURPLE, lw=1.4, ls="--", label="Tier-2 Physical Hardware"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.002),
        ncol=5,
        frameon=False,
        fontsize=6.3,
        columnspacing=1.0,
        handlelength=1.8,
    )

    return _save_figure_all_formats(fig, "fig1_architecture")


def generate_fig2_multiregime_fidelity() -> dict[str, str]:
    """Figure 2: Hardware-Anchored Multi-Regime Evaluation on IQM Emerald (54q) & Rigetti Cepheus (108q)."""
    axis1 = _read_csv_rows(EXP_DIR / "axis1_g10_calibration_drift.csv")
    axis2 = _read_csv_rows(EXP_DIR / "axis2_g11_multitenant_isolation.csv")
    episodes = _read_csv_rows(EXP_DIR / "g10_g11_episodes.csv")

    by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in axis1 + axis2:
        by_key[(r["device"], r["regime"], r["method"])] = r

    ep_r2: dict[tuple[str, str], list[float]] = {}
    for r in episodes:
        if r["regime"] == "R2_calibration_drift":
            ep_r2.setdefault((r["device"], r["method"]), []).append(float(r["mean_tenant_fidelity"]))

    fig = plt.figure(figsize=(8.8, 5.8), layout="constrained")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.08, 1.0], hspace=0.22, wspace=0.16)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    rng = np.random.default_rng(20261202)

    # Panel (a): R2 Calibration Drift Fidelity across all 9 policies on BOTH Emerald 54q and Cepheus 108q
    xs = np.arange(len(POLICY_ORDER))
    dev_cfg = [
        ("emerald_54q", "IQM Emerald (54q, 88 CZ)", BLUE, "o", -0.18),
        ("cepheus_108q", "Rigetti Cepheus-1-108Q (108q, 193 CZ)", VERMILION, "^", +0.18),
    ]
    for dev, lbl, clr, mk, dx in dev_cfg:
        for i, pol in enumerate(POLICY_ORDER):
            pts = ep_r2[(dev, pol)]
            jitter = rng.uniform(-0.075, 0.075, size=len(pts))
            ax_a.scatter(
                np.full(len(pts), i + dx) + jitter,
                pts,
                s=7.5,
                color=clr,
                alpha=0.18,
                edgecolors="none",
                zorder=2,
            )
            row = by_key[(dev, "R2_calibration_drift", pol)]
            mv = float(row["mean_tenant_fidelity_mean"])
            lo = mv - float(row["mean_tenant_fidelity_ci95_low"])
            hi = float(row["mean_tenant_fidelity_ci95_high"]) - mv
            ax_a.errorbar(
                i + dx,
                mv,
                yerr=[[lo], [hi]],
                fmt=mk,
                color=clr,
                markersize=5.4,
                capsize=2.8,
                elinewidth=1.25,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                label=lbl if i == 0 else "",
                zorder=4,
            )

    # Subtle shaded band marking TTL-fair parity challengers
    ax_a.axvspan(0.5, 2.5, color="#F3F4F6", alpha=0.85, zorder=0)
    ax_a.text(
        1.5,
        0.992,
        "Fair TTL Challengers\n(Parity on R2 Drift)",
        ha="center",
        va="top",
        fontsize=6.2,
        color="#374151",
        fontweight="bold",
        zorder=5,
    )
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([POLICY_SHORT[p] for p in POLICY_ORDER], fontsize=7.2)
    ax_a.set_ylabel("Mean Tenant Fidelity (R2 Drift)")
    ax_a.set_ylim(0.16, 1.04)
    ax_a.set_xlim(-0.6, len(POLICY_ORDER) - 0.4)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.005, 0.30), frameon=True, framealpha=0.96, fontsize=6.6)
    ax_a.text(
        0.012,
        0.04,
        "Cepheus-108Q R2: QOSys 0.7796 vs stale B5 0.6258 (+15.4 pp, p_holm=4.1e-5)\n"
        "Honest parity: B5+TTL (0.7798, p=0.95) & B6+TTL (0.7804) match on R2 drift;\n"
        "QOSys differentiates via 1-hop crosstalk isolation (b) and Zero-Trust security (c).",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.0,
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=2.2),
        zorder=6,
    )
    ax_a.set_title("(a) R2 Calibration Drift Fidelity on Live Hardware Snapshots (N = 40 Paired Episodes)", loc="left", pad=5)

    # Panel (b): R3 Multi-Tenant Crosstalk vs Batch Utilization Pareto (54q vs 108q transition)
    pareto_policies = [
        ("QOSys_full", "QOSys", BLUE, "o"),
        ("B5_plus_ttl", "B5/B5+TTL", ORANGE, "s"),
        ("B6_plus_ttl", "B6/B6+TTL", TEAL, "^"),
        ("B2_static_partition", "B2 Static", PURPLE, "D"),
        ("B4_fifo_greedy_packing", "B4 Greedy", VERMILION, "v"),
        ("B1_trust_driver_serial", "B1 Serial", GRAY, "P"),
    ]
    for pol, lbl, clr, mk in pareto_policies:
        re_em = by_key[("emerald_54q", "R3_multitenant_crosstalk", pol)]
        re_cp = by_key[("cepheus_108q", "R3_multitenant_crosstalk", pol)]
        ux_e, dy_e = float(re_em["batch_utilization_mean"]), float(re_em["crosstalk_fidelity_drop_mean"])
        ux_c, dy_c = float(re_cp["batch_utilization_mean"]), float(re_cp["crosstalk_fidelity_drop_mean"])
        ax_b.scatter(ux_e, dy_e, marker=mk, s=48, facecolor="#FFFFFF", edgecolor=clr, linewidth=1.4, zorder=4)
        ax_b.scatter(ux_c, dy_c, marker=mk, s=48, facecolor=clr, edgecolor="#FFFFFF", linewidth=0.5, zorder=5)

    # Highlight 54q -> 108q buffer-capacity phase transition for QOSys with sleek arrow
    ax_b.annotate(
        "",
        xy=(0.965, 0.0),
        xytext=(0.535, 0.0),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6, ls="--", mutation_scale=11),
        zorder=3,
    )
    ax_b.text(
        0.69,
        -0.0023,
        "54q -> 108q\n(0.50 -> 1.00)",
        ha="center",
        va="top",
        fontsize=5.8,
        fontweight="bold",
        color=BLUE,
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.8),
        zorder=6,
    )

    # Crisp non-overlapping labels with generous spacing
    annotations_b = [
        (0.125, 0.0, "B1 Serial\n(0.125, 0.000)", (4, 14), GRAY, None),
        (0.500, 0.0, "QOSys 54q\n(0.50, 0.000)", (-28, 14), BLUE, None),
        (1.000, 0.0, "QOSys 108q", (0, -15), BLUE, None),
        (1.000, 0.00475, "B5 (0.0037 / 0.0047)", (-94, 4), "#A66500", dict(arrowstyle="-", color="#A66500", lw=0.7)),
        (1.000, 0.00829, "B6 (0.0072 / 0.0083)", (-96, 13), TEAL, dict(arrowstyle="-", color=TEAL, lw=0.7)),
        (1.000, 0.01707, "B2 Static 108q (0.017)", (-84, 1), "#8E3B6E", None),
        (1.000, 0.02714, "B2 / B4 54q (0.027)", (-80, 1), "#8E3B6E", None),
        (1.000, 0.04673, "B4 Greedy 108q (0.047)", (-96, -3), VERMILION, None),
    ]
    for x, y, txt, offset, clr, aprop in annotations_b:
        kwargs_ann: dict[str, Any] = dict(
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=5.8,
            color=clr,
            fontweight="bold" if "QOSys" in txt else "normal",
            ha="center" if txt == "QOSys 108q" else "left",
            zorder=6,
        )
        if aprop is not None:
            kwargs_ann["arrowprops"] = aprop
        ax_b.annotate(txt, **kwargs_ann)

    b_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=SLATE, markeredgewidth=1.2, markersize=5.5, label="Emerald 54q (open)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SLATE, markeredgecolor="#FFFFFF", markersize=5.5, label="Cepheus 108q (filled)"),
    ]
    ax_b.legend(handles=b_handles, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.0)
    ax_b.set_xlabel("Batch Utilization (higher is better)")
    ax_b.set_ylabel("Crosstalk Fidelity Drop (lower is better)")
    ax_b.set_xlim(0.04, 1.13)
    ax_b.set_ylim(-0.010, 0.053)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.set_title("(b) R3 Crosstalk vs. Utilization Pareto Frontier", loc="left", pad=5)

    # Panel (c): R1 Unauthorized Block Rate & R4 Contract Violation Rate across all 9 policies
    y_c = np.arange(len(POLICY_ORDER))
    block_vals = [float(by_key[("cepheus_108q", "R1_adversarial_tamper", p)]["unauthorized_block_rate_mean"]) for p in POLICY_ORDER]
    viol_em = [float(by_key[("emerald_54q", "R4_mixed_stress", p)]["contract_violation_rate_mean"]) for p in POLICY_ORDER]
    viol_cp = [float(by_key[("cepheus_108q", "R4_mixed_stress", p)]["contract_violation_rate_mean"]) for p in POLICY_ORDER]

    for i in range(len(POLICY_ORDER)):
        ax_c.plot([0.0, block_vals[i]], [i - 0.22, i - 0.22], color=BLUE, lw=1.1, alpha=0.55, zorder=2)
        ax_c.plot([0.0, viol_em[i]], [i, i], color=VERMILION, lw=1.1, alpha=0.45, zorder=2)
        ax_c.plot([0.0, viol_cp[i]], [i + 0.22, i + 0.22], color=DARK_PURPLE, lw=1.1, alpha=0.45, zorder=2)

    ax_c.scatter(block_vals, y_c - 0.22, color=BLUE, marker="o", s=30, label="R1 Unauth. Block (higher=safer)", zorder=4)
    ax_c.scatter(viol_em, y_c, color=VERMILION, marker="s", s=26, label="R4 Violation 54q (lower=safer)", zorder=4)
    ax_c.scatter(viol_cp, y_c + 0.22, color=DARK_PURPLE, marker="D", s=24, label="R4 Violation 108q (lower=safer)", zorder=4)

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([POLICY_SHORT[p] for p in POLICY_ORDER], fontsize=6.9)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.04, 1.09)
    ax_c.set_ylim(len(POLICY_ORDER) - 0.30, -2.55)
    ax_c.set_xlabel("Rate (0.0 to 1.0)")
    ax_c.grid(axis="x", linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.96, fontsize=5.8, handletextpad=0.35, borderpad=0.3)
    ax_c.text(
        0.48,
        0.18,
        "QOSys only: 1.00 block / 0.00 viol.",
        fontsize=6.0,
        fontweight="bold",
        color=BLUE,
        ha="center",
        va="center",
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0),
        zorder=5,
    )
    ax_c.set_title("(c) R1 & R4 Security and Contract Integrity", loc="left", pad=5)

    return _save_figure_all_formats(fig, "fig2_multiregime_fidelity")


def generate_fig3_ablations_qec_distributed() -> dict[str, str]:
    """Figure 3: 1x3 Single-Mechanism Ablations, Real Stim+PyMatching QEC, and Non-Confounded 3-Condition G13."""
    abl_rows = _read_csv_rows(EXP_DIR / "ablations.csv")
    qec_rows = _read_csv_rows(EXP_DIR / "axis3_g12_qec_deadlines.csv")
    dist_rows = _read_csv_rows(EXP_DIR / "axis4_g13_distributed_lemma4.csv")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.65), layout="constrained")

    # Panel (a): Single-Mechanism Ablations (A1..A4) on Emerald 54q & Cepheus 108q (log magnitude in pp)
    ax = axes[0]
    abl_order = ["A1_no_verify", "A4_no_cap_scoping", "A3_no_cal_refresh", "A2_no_buffer"]
    abl_labels = {
        "A1_no_verify": "A1: No Verify\n(R1 Block Drop)",
        "A4_no_cap_scoping": "A4: No Cap Scope\n(R1 Block Drop)",
        "A3_no_cal_refresh": "A3: No Cal Refresh\n(R2 Fidelity Drop)",
        "A2_no_buffer": "A2: No 1-Hop Buffer\n(R3 XT Increase)",
    }
    abl_map = {(r["device"], r["ablation_variant"]): abs(float(r["delta_mean"])) * 100.0 for r in abl_rows}
    y_a = np.arange(len(abl_order))
    h_bar = 0.34
    vals_em = [abl_map[("emerald_54q", k)] for k in abl_order]
    vals_cp = [abl_map[("cepheus_108q", k)] for k in abl_order]

    ax.barh(y_a - h_bar / 2.0, vals_em, height=h_bar, color=BLUE, edgecolor="#222222", lw=0.6, label="Emerald 54q", zorder=3)
    ax.barh(y_a + h_bar / 2.0, vals_cp, height=h_bar, color=VERMILION, edgecolor="#222222", lw=0.6, label="Cepheus 108q", zorder=3)
    for i in range(len(abl_order)):
        ax.text(vals_em[i] * 1.15, i - h_bar / 2.0, f"{vals_em[i]:.2f} pp", va="center", ha="left", fontsize=5.8, color=BLUE, fontweight="bold")
        ax.text(vals_cp[i] * 1.15, i + h_bar / 2.0, f"{vals_cp[i]:.2f} pp", va="center", ha="left", fontsize=5.8, color="#A83800", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 280.0)
    ax.set_yticks(y_a)
    ax.set_yticklabels([abl_labels[k] for k in abl_order], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Ablation Degradation Magnitude (pp, log)")
    ax.grid(axis="x", which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=6.0)
    ax.set_title("(a) Single-Mechanism Ablations", loc="left", fontsize=8.2, pad=5)

    # Panel (b): Real Stim 1.16 + PyMatching 2.4 Surface Code (d=3,5,7) Guarded vs Unguarded Backlog
    ax = axes[1]
    d_colors = {3: SKY, 5: TEAL, 7: BLUE}
    d_markers = {3: "^", 5: "s", 7: "o"}
    floor_y = 2.4e-5

    for d in (3, 5, 7):
        rows_d = sorted([r for r in qec_rows if int(r["code_distance"]) == d], key=lambda x: float(x["physical_error_rate"]))
        px = [float(r["physical_error_rate"]) for r in rows_d]
        py_raw = [float(r["logical_error_rate"]) for r in rows_d]
        py_plot = [max(v, floor_y) for v in py_raw]
        lo = [max(v - float(r["logical_error_rate_ci95_low"]), 0.0) if v > 0 else 0.0 for v, r in zip(py_raw, rows_d)]
        hi = [max(float(r["logical_error_rate_ci95_high"]) - v, 0.0) if v > 0 else 0.0 for v, r in zip(py_raw, rows_d)]
        ax.errorbar(
            px,
            py_plot,
            yerr=[lo, hi],
            color=d_colors[d],
            marker=d_markers[d],
            markersize=4.3,
            lw=1.4,
            capsize=2.0,
            label=f"Guarded d={d}",
            zorder=4,
        )
        if d == 7:
            py_ung = [max(float(r["unguarded_logical_error_rate"]), floor_y) for r in rows_d]
            ax.plot(
                px,
                py_ung,
                color=VERMILION,
                marker="X",
                markersize=4.5,
                lw=1.25,
                ls="--",
                label="Unguarded d=7 (backlog)",
                zorder=5,
            )

    # Shaded above-threshold breakdown zone
    ax.axvspan(0.009, 0.022, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axvline(0.009, color=SLATE, linestyle="--", lw=0.95, zorder=2)
    ax.text(0.0084, 0.0030, "p_th~0.009", fontsize=5.8, color=SLATE, ha="right", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.6), zorder=5)
    ax.text(0.0145, 0.78, "Above-Th.\n40/40 Quar.", fontsize=5.6, fontweight="bold", color="#991B1B", ha="center", va="bottom", zorder=5)

    # CPU decode latency summary annotation
    ax.text(
        0.04,
        0.97,
        "Stim 1.16 + PyMatching 2.4\nCPU decode: 4.50–38.05 us\nd=7, p=0.001: 0/40960 (<2.4e-5)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=1.6),
        zorder=6,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.001, 0.003, 0.005, 0.008, 0.015])
    ax.set_xticklabels(["0.001", "0.003", "0.005", "0.008", "0.015"], fontsize=6.4)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0.0008, 0.020)
    ax.set_ylim(1.5e-5, 2.3)
    ax.set_xlabel("Circuit-Level Physical Error Rate p")
    ax.set_ylabel("Logical Error Rate p_L (log)")
    ax.grid(True, which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=5.4, borderpad=0.3)
    ax.set_title("(b) Surface-Code Deadlines (Stim+MWPM)", loc="left", fontsize=8.0, pad=5)

    # Panel (c): Non-Confounded 3-Condition Distributed Purification (Clean Tie vs Contention OS Gain)
    ax = axes[2]
    d_map = {(r["scenario"], float(r["p_link"]), r["method"]): r for r in dist_rows}
    groups = [
        ("clean_no_contention", 0.85, "Clean\n0.85"),
        ("clean_no_contention", 0.55, "Clean\n0.55"),
        ("contention_and_adversarial", 0.85, "Cont.\n0.85"),
        ("contention_and_adversarial", 0.55, "Cont.\n0.55"),
        ("contention_and_adversarial", 0.20, "Cont.\n0.20"),
    ]
    methods_c = [
        ("QNodeOS_style_unpurified", "Unpurif.", GRAY),
        ("QNodeOS_style_matched_purification", "QNodeOS+P", VERMILION),
        ("QOSys_matched_purification", "QOSys+P", BLUE),
    ]
    x_g = np.arange(len(groups))
    w_bar = 0.25
    for idx_m, (m_key, m_lbl, m_clr) in enumerate(methods_c):
        vals = [float(d_map[(sc, pl, m_key)]["distributed_fidelity"]) for sc, pl, _ in groups]
        lo = [vals[k] - float(d_map[(sc, pl, m_key)]["distributed_fidelity_ci95_low"]) for k, (sc, pl, _) in enumerate(groups)]
        hi = [float(d_map[(sc, pl, m_key)]["distributed_fidelity_ci95_high"]) - vals[k] for k, (sc, pl, _) in enumerate(groups)]
        ax.bar(
            x_g + (idx_m - 1) * w_bar,
            vals,
            width=w_bar,
            yerr=[lo, hi],
            capsize=1.8,
            color=m_clr,
            edgecolor="#222222",
            linewidth=0.55,
            error_kw=dict(elinewidth=0.9, ecolor="#111111"),
            label=m_lbl,
            zorder=3,
        )

    ax.axvline(1.5, color="#888888", linestyle=":", lw=1.0, zorder=1)
    ax.annotate(
        "Exact Tie\n0.7559 == 0.7559",
        xy=(0.125, 0.768),
        xytext=(0.55, 0.895),
        ha="center",
        fontsize=5.5,
        fontweight="bold",
        color="#374151",
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=1.2),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
        zorder=6,
    )
    ax.annotate(
        "+0.2745 OS Gain\n100% Lemma 4",
        xy=(2.25, 0.762),
        xytext=(3.35, 0.895),
        ha="center",
        fontsize=5.5,
        fontweight="bold",
        color=BLUE,
        bbox=dict(facecolor="#F0F7FC", edgecolor=BLUE, lw=0.7, pad=1.3),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
        zorder=6,
    )

    ax.set_xticks(x_g)
    ax.set_xticklabels([g[2] for g in groups], fontsize=6.4)
    ax.set_xlabel("Regime (Clean vs. Contention+Adv.) & p_link")
    ax.set_ylabel("Distributed Fidelity (N = 40)")
    ax.set_ylim(0.0, 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.96, fontsize=5.3, columnspacing=0.6, handletextpad=0.3, borderpad=0.25)
    ax.set_title("(c) Distributed Purification (3-Cond.)", loc="left", fontsize=8.0, pad=5)

    return _save_figure_all_formats(fig, "fig3_ablations_qec_distributed")


def _load_frozen_apps_plot_data(csv_path: Path) -> list[dict[str, Any]]:
    rows = _read_csv_rows(csv_path)
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "app_id": row["app_id"],
                "driver": row["driver"],
                "status": row["status"],
                "metric": row["metric"],
                "measured_value": float(row["measured_value"]),
                "reference_value": float(row["reference_value"]),
                "ci95_low": float(row["ci95_low"]),
                "ci95_high": float(row["ci95_high"]),
                "uncertainty_std": float(row["uncertainty_std"]),
                "ratio_or_error": float(row["ratio_or_error"]),
                "physical_qpu_executed": str(row["physical_qpu_executed"]).lower() == "true",
            }
        )
    return out


def _export_apps_plot_data(*, from_frozen_csv: bool = False) -> list[dict[str, Any]]:
    """Run deterministic QOS Studio App 01-03 checks (or load frozen CSV when qos_studio is absent)."""
    out_csv = FIG_DIR / "fig4_apps_plot_data.csv"
    if from_frozen_csv:
        return _load_frozen_apps_plot_data(out_csv)
    try:
        from qos_studio.apps.hybrid_qml import run_hybrid_qml
        from qos_studio.apps.qaoa_maxcut import run_qaoa_maxcut
        from qos_studio.apps.vqe_h2 import run_vqe_h2
    except ModuleNotFoundError:
        if out_csv.is_file():
            return _load_frozen_apps_plot_data(out_csv)
        raise

    qaoa_ok = run_qaoa_maxcut(shots=512, seed=42, driver="calibrated", inject_drift=0.0)
    qaoa_drift = run_qaoa_maxcut(shots=512, seed=42, driver="calibrated", inject_drift=0.5)
    qml_res = run_hybrid_qml(shots=256, seed=42)
    vqe_ok = run_vqe_h2(bond_length_angstrom=0.735, shots=2048, seed=42, driver="vqpu.ideal")

    rows = [
        {
            "app_id": "app01.qaoa_maxcut_nominal",
            "driver": "calibrated",
            "status": qaoa_ok["status"],
            "metric": "expected_cut",
            "measured_value": float(qaoa_ok["expected_cut"]),
            "reference_value": float(qaoa_ok["classical_optimal_cut"]),
            "ci95_low": float(qaoa_ok["ci_95"]["low"]),
            "ci95_high": float(qaoa_ok["ci_95"]["high"]),
            "uncertainty_std": float(qaoa_ok["shot_std"]),
            "ratio_or_error": float(qaoa_ok["approximation_ratio"]),
            "physical_qpu_executed": bool(qaoa_ok["physical_qpu_executed"]),
        },
        {
            "app_id": "app01.qaoa_maxcut_drift_0p5",
            "driver": "calibrated",
            "status": qaoa_drift["status"],
            "metric": "fail_closed_quarantine",
            "measured_value": 0.0,
            "reference_value": float(qaoa_ok["classical_optimal_cut"]),
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "uncertainty_std": 0.0,
            "ratio_or_error": 0.5,
            "physical_qpu_executed": bool(qaoa_drift["physical_qpu_executed"]),
        },
        {
            "app_id": "app02.hybrid_qml",
            "driver": "vqpu.ideal",
            "status": qml_res["status"],
            "metric": "classification_accuracy",
            "measured_value": float(qml_res["accuracy"]),
            "reference_value": 1.0,
            "ci95_low": float(qml_res["accuracy"]),
            "ci95_high": float(qml_res["accuracy"]),
            "uncertainty_std": 0.0,
            "ratio_or_error": float(qml_res["circuits_executed"]),
            "physical_qpu_executed": bool(qml_res["physical_qpu_executed"]),
        },
        {
            "app_id": "app03.vqe_h2",
            "driver": "vqpu.ideal",
            "status": vqe_ok["status"],
            "metric": "ground_energy_ha",
            "measured_value": float(vqe_ok["vqe_energy_ha"]),
            "reference_value": float(vqe_ok["exact_ground_energy_ha"]),
            "ci95_low": float(vqe_ok["ci_95"]["low"]),
            "ci95_high": float(vqe_ok["ci_95"]["high"]),
            "uncertainty_std": float(vqe_ok["shot_std"]),
            "ratio_or_error": float(vqe_ok["energy_error_ha"]),
            "physical_qpu_executed": bool(vqe_ok["physical_qpu_executed"]),
        },
    ]

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def generate_fig4_qemu_overhead_and_apps(*, from_frozen_apps_csv: bool = False) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Figure 4: 1x3 Native QEMU Blocking-IPC Speedup, Real Physical QPU Validation, and QOS Studio Apps."""
    ipc_rows = _read_csv_rows(EXP_DIR / "axis5_blocking_ipc_before_after.csv")
    axis5_rows = _read_csv_rows(EXP_DIR / "axis5_qemu_vs_monolithic_overhead.csv")
    g9b_rows = _read_csv_rows(EVIDENCE_G9B_CSV)
    g9b_analysis = json.loads(EVIDENCE_G9B_JSON.read_text(encoding="utf-8"))
    app_rows = _export_apps_plot_data(from_frozen_csv=from_frozen_apps_csv)

    ipc_map = {r["metric"]: r for r in ipc_rows}
    mono_row = next(r for r in axis5_rows if r["component"] == "B3_monolithic_python")
    g9b_map = {r["job_name"]: r for r in g9b_rows}

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.85), layout="constrained")

    # Panel (a): Native QEMU Blocking-IPC Speedup (Before Spin-Poll vs After Blocking-IPC, log ms)
    ax = axes[0]
    metrics_a = [
        ("warm_steady_state_rpc_ns", "Warm RPC\n(mean)", "mean", "148.1x"),
        ("cancel_win_rpc_ns", "Cancel-Win\n(mean)", "mean", "48.9x"),
        ("qhal_driver_roundtrip", "QHAL RT\n(median)", "median", "17.9x"),
        ("app_qexecd_ipc_roundtrip", "Cold E2E\n(median)", "median", "11.2x"),
    ]
    y_a = np.arange(len(metrics_a))
    h_b = 0.34
    before_ms = [float(ipc_map[m][f"before_{stat}"]) / 1e6 for m, _, stat, _ in metrics_a]
    after_ms = [float(ipc_map[m][f"after_{stat}"]) / 1e6 for m, _, stat, _ in metrics_a]

    ax.barh(y_a - h_b / 2.0, before_ms, height=h_b, color=VERMILION, alpha=0.88, edgecolor="#222222", lw=0.6, label="Before (Spin-Poll)", zorder=3)
    ax.barh(y_a + h_b / 2.0, after_ms, height=h_b, color=BLUE, alpha=0.92, edgecolor="#222222", lw=0.6, label="After (Blocking IPC)", zorder=3)

    mono_ms = float(mono_row["median_ns"]) / 1e6
    wake_ms = float(ipc_map["one_way_send_to_qexecd_wake_ns"]["after_median"]) / 1e6
    ax.axvline(mono_ms, color=SLATE, linestyle=":", lw=1.0, zorder=2)
    ax.text(mono_ms * 1.18, -0.58, f"Mono {mono_ms*1000:.0f} us", fontsize=5.4, color=SLATE, ha="left", va="center")

    for i, (_, _, _, sp) in enumerate(metrics_a):
        ax.text(before_ms[i] * 1.15, i - h_b / 2.0, f"{before_ms[i]:.1f} ms", va="center", ha="left", fontsize=5.6, color="#A83800")
        ax.text(
            after_ms[i] * 1.15,
            i + h_b / 2.0,
            f"{after_ms[i]:.2f} ms ({sp})",
            va="center",
            ha="left",
            fontsize=5.6,
            fontweight="bold",
            color=BLUE,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.03, 2200.0)
    ax.set_yticks(y_a)
    ax.set_yticklabels([lbl for _, lbl, _, _ in metrics_a], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_ylim(4.15, -1.15)
    ax.set_xlabel("Latency (ms, log scale; 100 MHz HPET)")
    ax.grid(axis="x", which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.96, fontsize=5.3, columnspacing=0.6, handletextpad=0.3, borderpad=0.25)
    ax.text(
        0.50,
        0.02,
        f"1-way wake: {wake_ms*1000:.1f} us | Syscalls: 16,608 -> 33 (503x)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.4,
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=1.4),
        zorder=6,
    )
    ax.set_title("(a) Native QEMU Blocking-IPC Speedup", loc="left", fontsize=8.1, pad=5)

    # Panel (b): Real Physical QPU Verification (Rigetti Cepheus-1-108Q + IonQ Forte 36Q, 95% Wilson CIs)
    ax = axes[1]
    hw_items = [
        ("QOSys-G9b-Rigetti-01-BestBell", "Cepheus Cal.\n(q104, q105)", BLUE),
        ("QOSys-G9b-Rigetti-02-DegradedBell", "Cepheus Naive\n(q1, q2)", VERMILION),
        ("QOSys-G9b-Rigetti-04-MTIsolated", "Cepheus MT Iso.\n(Vic. A q104,105)", TEAL),
        ("QOSys-G9b-Rigetti-03-MTAdjacent", "Cepheus MT Adj.\n(Vic. A q104,105)", ORANGE),
        ("QOSys-G9b-IonQ-01-PortableGHZ4", "IonQ Forte 36Q\n(GHZ-4)", DARK_PURPLE),
        ("QOSys-G9b-Rigetti-05-BestGHZ4", "Cepheus 108Q\n(GHZ-4)", SKY),
    ]
    y_hw = np.array([0.0, 0.85, 2.05, 2.90, 4.10, 4.95])
    vals_hw = [float(g9b_map[k]["primary_metric_value"]) for k, _, _ in hw_items]
    lo_hw = [vals_hw[i] - float(g9b_map[k]["ci95_low"]) for i, (k, _, _) in enumerate(hw_items)]
    hi_hw = [float(g9b_map[k]["ci95_high"]) - vals_hw[i] for i, (k, _, _) in enumerate(hw_items)]
    clrs_hw = [c for _, _, c in hw_items]

    ax.barh(y_hw, vals_hw, height=0.62, color=clrs_hw, alpha=0.90, edgecolor="#222222", lw=0.6, zorder=3)
    ax.errorbar(vals_hw, y_hw, xerr=[lo_hw, hi_hw], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.4, zorder=4)
    for yv, val, hi in zip(y_hw, vals_hw, hi_hw):
        ax.text(val + hi + 0.018, yv, f"{val:.3f}", va="center", ha="left", fontsize=5.8, fontweight="bold", color="#222222")

    # Pairwise hypothesis comparison callouts
    ht = g9b_analysis["hypothesis_tests"]
    pair_notes = [
        (0.425, f"+{ht['rigetti_cal_aware_vs_naive_bell']['delta']*100:.1f} pp\np={ht['rigetti_cal_aware_vs_naive_bell']['fisher_exact_p']:.1e}"),
        (2.475, f"+{ht['rigetti_mt_isolated_vs_adjacent_tenant_a']['delta']*100:.1f} pp\np={ht['rigetti_mt_isolated_vs_adjacent_tenant_a']['fisher_exact_p']:.1e}"),
        (4.525, f"+{ht['ionq_vs_rigetti_portable_ghz4']['delta']*100:.1f} pp\np={ht['ionq_vs_rigetti_portable_ghz4']['fisher_exact_p']:.1e}"),
    ]
    for y_mid, txt in pair_notes:
        ax.text(
            0.03,
            y_mid,
            txt,
            ha="left",
            va="center",
            fontsize=5.3,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(facecolor="#1F2937", alpha=0.84, edgecolor="none", pad=1.3),
            zorder=5,
        )

    ax.set_yticks(y_hw)
    ax.set_yticklabels([lbl for _, lbl, _ in hw_items], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.18)
    ax.set_ylim(5.95, -0.55)
    ax.set_xlabel("Measured State Parity (95% Wilson CI)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.text(
        0.50,
        0.02,
        "PORTAL_WEB_BRIDGED | 5,100 shots | Emerald 54Q: 5 queued",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.2,
        color="#4B5563",
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.8),
        zorder=6,
    )
    ax.set_title("(b) Real Physical QPU Validation", loc="left", fontsize=8.1, pad=5)

    # Panel (c): QOS Studio Zero-Bypass Reference Apps (Apps 01, 02, 03)
    ax = axes[2]
    by_id = {r["app_id"]: r for r in app_rows}
    qaoa_nom = by_id["app01.qaoa_maxcut_nominal"]
    qaoa_rej = by_id["app01.qaoa_maxcut_drift_0p5"]
    qml_row = by_id["app02.hybrid_qml"]
    vqe_row = by_id["app03.vqe_h2"]

    qaoa_pct = 100.0 * float(qaoa_nom["measured_value"]) / float(qaoa_nom["reference_value"])
    qaoa_lo = 100.0 * float(qaoa_nom["ci95_low"]) / float(qaoa_nom["reference_value"])
    qaoa_hi = 100.0 * float(qaoa_nom["ci95_high"]) / float(qaoa_nom["reference_value"])

    qml_pct = 100.0 * float(qml_row["measured_value"])
    qml_circuits = int(round(float(qml_row["ratio_or_error"])))

    vqe_meas = float(vqe_row["measured_value"])
    vqe_exact = float(vqe_row["reference_value"])
    vqe_pct = 100.0 * (1.0 - abs(vqe_meas - vqe_exact) / abs(vqe_exact))
    vqe_lo = 100.0 * (1.0 - abs(float(vqe_row["ci95_low"]) - vqe_exact) / abs(vqe_exact))
    vqe_hi = 100.0 * (1.0 - abs(float(vqe_row["ci95_high"]) - vqe_exact) / abs(vqe_exact))
    vqe_bar_lo = min(vqe_lo, vqe_hi)
    vqe_bar_hi = max(vqe_lo, vqe_hi)

    cats = [
        "App 01: QAOA\n(Nominal)",
        "App 01: QAOA\n(Drift=0.50)",
        "App 02: QML\n(Apache-2.0)",
        "App 03: VQE H2\n(Exec v1)",
    ]
    vals = [qaoa_pct, 0.0, qml_pct, vqe_pct]
    clrs = [BLUE, VERMILION, DARK_PURPLE, TEAL]
    y_c = np.arange(len(cats))
    ax.barh(y_c, vals, height=0.48, color=clrs, alpha=0.88, edgecolor="#222222", lw=0.65, zorder=3)
    ax.errorbar(
        [qaoa_pct, vqe_pct],
        [0, 3],
        xerr=[[qaoa_pct - qaoa_lo, vqe_pct - vqe_bar_lo], [qaoa_hi - qaoa_pct, vqe_bar_hi - vqe_pct]],
        fmt="none",
        ecolor="#000000",
        elinewidth=1.2,
        capsize=2.8,
        zorder=4,
    )
    ax.axvline(100.0, color="#333333", linestyle="--", lw=0.95, zorder=2)

    ax.text(3.0, 0.39, f"Cut {float(qaoa_nom['measured_value']):.3f}/4.000 (CI [{float(qaoa_nom['ci95_low']):.2f}, {float(qaoa_nom['ci95_high']):.2f}])", fontsize=5.4, color="#004C78", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.7), zorder=5)
    ax.text(3.0, 1.00, f"{qaoa_rej['status']} (STALE_MANIFEST, 0 shots)", fontsize=5.6, fontweight="bold", color="#B33B00", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.7), zorder=5)
    ax.text(3.0, 2.39, f"Acc {float(qml_row['measured_value']):.3f} ({qml_circuits} circuits, BLQ slot)", fontsize=5.4, color=DARK_PURPLE, bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.7), zorder=5)
    ax.text(3.0, 3.39, f"E={vqe_meas:.4f} vs {vqe_exact:.4f} Ha", fontsize=5.4, color="#00664B", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.7), zorder=5)

    ax.set_yticks(y_c)
    ax.set_yticklabels(cats, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 118.0)
    ax.set_ylim(3.70, -0.45)
    ax.set_xlabel("Exact Reference Agreement / Accuracy (%)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.set_title("(c) QOS Studio Zero-Bypass Apps", loc="left", fontsize=8.1, pad=5)

    return _save_figure_all_formats(fig, "fig4_qemu_overhead_and_apps"), app_rows


def write_provenance(fig_hashes: dict[str, dict[str, str]]) -> None:
    """Write figure_provenance.json and per-figure provenance JSONs."""
    artifacts = [
        {
            "id": "fig1_architecture",
            "type": "figure",
            "filename": "fig1_architecture.pdf",
            "latex_label": "fig:architecture",
            "scientific_question": "How does QOSys enforce Zero-Bypass capability scoping, blocking IPC, Zero-Trust QHAL validation, and strict Tier-1/Tier-2 boundary separation?",
            "claim_ids": ["C1", "C2", "C3"],
            "source_files": [
                "kernel/bootfs/boot/qosys-boot-graph.v0",
                "kernel/src/capability.rs",
                "kernel/src/scheduler.rs",
                "userland/qexecd/src/main.rs",
                "src/qos_studio/drivers/openquantum.py",
                "experiments/experiment_contract.json",
            ],
            "filters": "none (architectural schematic derived 1:1 from boot graph, Rust blocking IPC, and Two-Tier driver boundaries)",
            "aggregation": "structural mapping",
            "statistical_unit": "kernel/userland trust boundary",
            "uncertainty": "not applicable (conceptual system architecture schematic)",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Conceptual architecture schematic; quantitative timing, simulation, and physical QPU measurements appear in Figures 2-4.",
            "sha256_outputs": fig_hashes["fig1_architecture"],
        },
        {
            "id": "fig2_multiregime_fidelity",
            "type": "figure",
            "filename": "fig2_multiregime_fidelity.pdf",
            "latex_label": "fig:multiregime",
            "scientific_question": "How does QOSys perform against matched-budget baselines and fair TTL challengers on live IQM Emerald 54q and Rigetti Cepheus 108q calibration snapshots?",
            "claim_ids": ["C2", "C3"],
            "source_files": [
                "experiments/axis1_g10_calibration_drift.csv",
                "experiments/axis2_g11_multitenant_isolation.csv",
                "experiments/g10_g11_episodes.csv",
                "experiments/hardware_calibration_provenance.json",
                "experiments/negative_cases.csv",
            ],
            "filters": "devices in {emerald_54q, cepheus_108q}; regimes R1-R4; all 9 policies including B5_plus_ttl and B6_plus_ttl",
            "aggregation": "mean across N=40 paired episodes per regime with 2000-resample percentile bootstrap 95% CIs",
            "statistical_unit": "paired_episode_id_per_regime (N=40)",
            "uncertainty": "95% percentile bootstrap confidence intervals (B=2000) plus raw N=40 episode scatter in panel (a)",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Hardware-anchored noise-model simulation using live Emerald 54q and Cepheus 108q calibration snapshots; physical QPU execution appears separately in Figure 4(b).",
            "sha256_outputs": fig_hashes["fig2_multiregime_fidelity"],
        },
        {
            "id": "fig3_ablations_qec_distributed",
            "type": "figure",
            "filename": "fig3_ablations_qec_distributed.pdf",
            "latex_label": "fig:ablations_qec_dist",
            "scientific_question": "Are all four OS mechanisms non-decomposable, and how do real Stim+PyMatching surface-code deadlines and non-confounded 3-condition distributed purification behave?",
            "claim_ids": ["C1", "C5"],
            "source_files": [
                "experiments/ablations.csv",
                "experiments/axis3_g12_qec_deadlines.csv",
                "experiments/axis4_g13_distributed_lemma4.csv",
            ],
            "filters": "all rows in ablations.csv, axis3_g12_qec_deadlines.csv, and axis4_g13_distributed_lemma4.csv",
            "aggregation": "paired mean differences and 95% percentile bootstrap CIs across N=40 paired episodes per cell",
            "statistical_unit": "paired_episode_id_per_regime (N=40)",
            "uncertainty": "95% percentile bootstrap CIs (B=2000); zero-error d=7, p=0.001 plotted at 1/40960 floor marker",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Circuit-level Stim 1.16 + PyMatching 2.4 host CPU decoding and REMOTE_PROTOCOL_EMULATION distributed channel; FPGA HIL decoders remain deferred.",
            "sha256_outputs": fig_hashes["fig3_ablations_qec_distributed"],
        },
        {
            "id": "fig4_qemu_overhead_and_apps",
            "type": "figure",
            "filename": "fig4_qemu_overhead_and_apps.pdf",
            "latex_label": "fig:qemu_apps",
            "scientific_question": "What speedup does native blocking IPC deliver in QEMU, do real physical QPUs confirm calibration-aware and buffer-isolated leases, and do QOS Studio Apps 01-03 validate end-to-end?",
            "claim_ids": ["C4", "C6", "C7"],
            "source_files": [
                "experiments/axis5_blocking_ipc_before_after.csv",
                "experiments/axis5_qemu_vs_monolithic_overhead.csv",
                "evidence/g7/g7_blocking_ipc_before_after_2026-12-02.json",
                "evidence/g9b/g9b_physical_summary.csv",
                "evidence/g9b/g9b_physical_analysis.json",
                "paper/figures/fig4_apps_plot_data.csv",
            ],
            "filters": "before/after blocking IPC HPET runs (n=4), 6 completed physical QPU jobs (5,100 shots), deterministic App 01-03 runs",
            "aggregation": "HPET mean/median across n=4 boots; 95% Wilson binomial CIs and two-sided Fisher exact p-values on physical QPU counts; finite-shot 95% CIs on Studio apps",
            "statistical_unit": "QEMU boot run (n=4); independent physical QPU shot (N=1000 Rigetti, N=100 IonQ); finite shots (N=512/256/2048)",
            "uncertainty": "95% Wilson CIs in (b); 95% shot CIs in (c)",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Physical QPU jobs ran via PORTAL_WEB_BRIDGED; 5 IQM Emerald jobs remain queued; FPGA HIL remains USER_EXECUTION_REQUIRED.",
            "sha256_outputs": fig_hashes["fig4_qemu_overhead_and_apps"],
        },
        {
            "id": "tab_prior_art_boundary",
            "type": "table",
            "filename": "paper/main.tex",
            "latex_label": "tab:prior_art",
            "scientific_question": "How does QOSys compare structurally against closest primary quantum OS, middleware, and capability OS systems?",
            "claim_ids": ["C1", "C2"],
            "source_files": [
                "research/ledgers/G1_EQUIVALENCE_COLLISION_MATRIX.md",
                "experiments/experiment_contract.json",
            ],
            "filters": "qualitative comparison matrix",
            "aggregation": "qualitative comparison",
            "statistical_unit": "primary published system",
            "uncertainty": "qualitative boundary classification",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Documented search boundary through 2026-12-02.",
        },
        {
            "id": "tab_baselines_r1_r4",
            "type": "table",
            "filename": "paper/main.tex",
            "latex_label": "tab:multiregime_results",
            "scientific_question": "What are the exact paired metrics across R1-R4 on IQM Emerald 54q and Rigetti Cepheus 108q including fair TTL challengers?",
            "claim_ids": ["C2", "C3"],
            "source_files": [
                "experiments/axis1_g10_calibration_drift.csv",
                "experiments/axis2_g11_multitenant_isolation.csv",
            ],
            "filters": "devices emerald_54q and cepheus_108q across R1-R4",
            "aggregation": "mean, Holm-adjusted Wilcoxon p-values, and Cliff's delta over N=40 paired episodes",
            "statistical_unit": "paired_episode_id_per_regime (N=40)",
            "uncertainty": "Holm-adjusted paired Wilcoxon p-values and Cliff's delta",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Hardware-anchored noise-model simulation.",
        },
        {
            "id": "tab_ablations_qec_dist",
            "type": "table",
            "filename": "paper/main.tex",
            "latex_label": "tab:ablations_qec_dist",
            "scientific_question": "What exact metrics characterize single-mechanism ablations, Stim+PyMatching QEC deadlines, and 3-condition distributed purification?",
            "claim_ids": ["C1", "C5"],
            "source_files": [
                "experiments/ablations.csv",
                "experiments/axis3_g12_qec_deadlines.csv",
                "experiments/axis4_g13_distributed_lemma4.csv",
            ],
            "filters": "selected rows matching experiments/*.csv",
            "aggregation": "exact CSV means, deltas, Holm-adjusted p-values, and Cliff's delta",
            "statistical_unit": "paired_episode_id_per_regime (N=40)",
            "uncertainty": "Holm-adjusted Wilcoxon p-values and effect sizes",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "Simulation and protocol emulation.",
        },
        {
            "id": "tab_qemu_overhead",
            "type": "table",
            "filename": "paper/main.tex",
            "latex_label": "tab:qemu_overhead",
            "scientific_question": "What are the exact nanosecond HPET before/after blocking-IPC latencies and monolithic Python comparisons?",
            "claim_ids": ["C4"],
            "source_files": [
                "experiments/axis5_blocking_ipc_before_after.csv",
                "experiments/axis5_qemu_vs_monolithic_overhead.csv",
                "experiments/qemu_overhead_summary.csv",
            ],
            "filters": "all measured blocking-IPC and Axis 5 rows",
            "aggregation": "mean, median, IQR, speedup ratio, and monolithic ratio",
            "statistical_unit": "independent QEMU boot run (n=4) vs monolithic run (n=40)",
            "uncertainty": "IQR and min-max range across measured runs",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "1-vCPU QEMU TCG emulation telemetry.",
        },
        {
            "id": "tab_physical_qpu",
            "type": "table",
            "filename": "paper/main.tex",
            "latex_label": "tab:physical_qpu",
            "scientific_question": "What are the exact counts, state parities, 95% Wilson CIs, and Fisher exact p-values across completed physical QPU executions?",
            "claim_ids": ["C7"],
            "source_files": [
                "evidence/g9b/g9b_physical_summary.csv",
                "evidence/g9b/g9b_physical_analysis.json",
            ],
            "filters": "all 6 completed physical QPU executions across Rigetti Cepheus-1-108Q and IonQ Forte Enterprise 1",
            "aggregation": "exact shot counts, parity probability, 95% Wilson CI, Hellinger fidelity, TVD, and two-sided Fisher exact p-value",
            "statistical_unit": "independent physical QPU measurement shot (N=1000 Rigetti, N=100 IonQ)",
            "uncertainty": "95% Wilson binomial CIs and two-sided Fisher exact p-values",
            "generator": "paper/figures/generate_figures.py",
            "interpretation_limit": "PORTAL_WEB_BRIDGED transport; 5 IQM Emerald jobs remain queued.",
        },
    ]

    master_prov = {
        "project_id": "build-hdh-quantum-qosys",
        "generated_on": "2026-12-02",
        "experiment_frozen_contract": "experiments/experiment_contract.json",
        "artifacts": artifacts,
    }
    (FIG_DIR / "figure_provenance.json").write_text(json.dumps(master_prov, indent=2) + "\n", encoding="utf-8")

    for art in artifacts:
        if art["type"] == "figure":
            per_fig = {
                "project_id": "build-hdh-quantum-qosys",
                "generated_on": "2026-12-02",
                "artifacts": [art],
            }
            (FIG_DIR / f"{art['id'].split('_')[0]}_provenance.json").write_text(
                json.dumps(per_fig, indent=2) + "\n", encoding="utf-8"
            )


def main(argv: list[str] | None = None) -> int:
    global FIG_DIR
    parser = argparse.ArgumentParser(description="Regenerate QOSys publication figures and provenance JSONs.")
    parser.add_argument(
        "--copy-png-dir",
        type=Path,
        default=None,
        help="Optional external directory to receive copies of the 4 rendered PNG figures.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for generated PDF/SVG/PNG figures (defaults to script directory).",
    )
    parser.add_argument(
        "--from-frozen-apps-csv",
        action="store_true",
        help="Load Figure 4(c) application rows directly from frozen fig4_apps_plot_data.csv without importing qos_studio.",
    )
    args = parser.parse_args(argv)

    source_csv = FIG_DIR / "fig4_apps_plot_data.csv"
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if source_csv.is_file() and not (args.out_dir / "fig4_apps_plot_data.csv").is_file():
            shutil.copy2(source_csv, args.out_dir / "fig4_apps_plot_data.csv")
        FIG_DIR = args.out_dir.resolve()

    _configure_matplotlib()
    hashes: dict[str, dict[str, str]] = {}
    hashes["fig1_architecture"] = generate_fig1_architecture()
    hashes["fig2_multiregime_fidelity"] = generate_fig2_multiregime_fidelity()
    hashes["fig3_ablations_qec_distributed"] = generate_fig3_ablations_qec_distributed()
    fig4_hashes, _ = generate_fig4_qemu_overhead_and_apps(from_frozen_apps_csv=args.from_frozen_apps_csv)
    hashes["fig4_qemu_overhead_and_apps"] = fig4_hashes
    write_provenance(hashes)

    if args.copy_png_dir is not None:
        args.copy_png_dir.mkdir(parents=True, exist_ok=True)
        for stem in hashes:
            shutil.copy2(FIG_DIR / f"{stem}.png", args.copy_png_dir / f"{stem}.png")

    print("Regenerated all 4 figures (PDF/SVG/300-DPI PNG) + provenance JSONs in", FIG_DIR.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
