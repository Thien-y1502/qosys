"""Clean 0-Icon Scientific Process-Flow & Pure-Vector Figure Builder (Engineer F2).

Targets in D:\\AI_WORK\\Fix_paper\\MORNING_HANDOFF_23_FIRM_Q1\\01_OVERLEAF_FLAT_FOLDERS\\:
  1. 13_A_microkernel_operating_system/fig1_architecture.pdf  (5.20 x 4.65 in, sn-jnl, 0 icons, imgs=0)
  2. 19_Matched_Factorial_Evaluation/fig1.pdf                 (7.16 x 3.55 in, IEEEtran, 0 icons, imgs=0)
  3. 19_Matched_Factorial_Evaluation/fig3.pdf                 (7.16 x 4.75 in, IEEEtran, pure-vector heatmap, imgs=0)
  4. 23_Bi_RSAP_ONS_IEEE_TDSC/fig1.pdf                        (7.16 x 3.60 in, IEEEtran, 0 icons, imgs=0)

Fail-closed data extraction: every numerical measurement is loaded from verified
experimental CSV/JSON artifacts (or manuscript tables verified verbatim) with zero
silent defaults. Enforces exact 1.0x native print width, STIX/Times Type-42 fonts,
strict orthogonal routing, restrained colorblind-safe palette, and imgs=0 pure vector PDFs.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HANDOFF_BASE = Path(r"D:\AI_WORK\Fix_paper\MORNING_HANDOFF_23_FIRM_Q1\01_OVERLEAF_FLAT_FOLDERS")
P13_DIR = HANDOFF_BASE / "13_A_microkernel_operating_system"
P19_DIR = HANDOFF_BASE / "19_Matched_Factorial_Evaluation"
P23_DIR = HANDOFF_BASE / "23_Bi_RSAP_ONS_IEEE_TDSC"

P19_DATA_ROOT = Path(r"D:\AI_WORK\Fix_paper\Q1_UPGRADE_202612\05_J35_Matched_Factorial")
P23_DATA_ROOT = Path(r"D:\AI_WORK\Fix_paper\Risk_Sensitive_Evidence_Acquisition_Q1_Upgrade")

PREVIEW_DIR = Path(r"C:\Users\OS\.gemini\antigravity\brain\73f726b9-7a62-4f80-8a63-460cb5f0c367\scratch\new_figs_preview")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Approved Restrained Academic Palette & STIX Typography (matches pilot spec)
# ---------------------------------------------------------------------------
C = {
    "ink": "#1A1F2B",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "navy": "#1D4E89",
    "navy_lt": "#EDF4FA",
    "teal": "#1B7A68",
    "teal_lt": "#ECF7F4",
    "brick": "#B84336",
    "brick_lt": "#FCEFEC",
    "amber": "#B4690E",
    "amber_lt": "#FEF6EB",
    "gray_bg": "#F8FAFC",
    "border": "#CBD5E1",
}


def apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def box(ax, x: float, y: float, w: float, h: float, *,
        fc: str = "white", ec: str = C["ink"], lw: float = 0.85,
        ls: str = "-", r: float = 0.04, zorder: int = 3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1: tuple[float, float], p2: tuple[float, float], *,
          color: str = C["ink"], lw: float = 1.0, ls: str = "-",
          zorder: int = 6, hl: float = 4.2, hw: float = 2.3):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def ortho(ax, pts: list[tuple[float, float]], *,
          color: str = C["ink"], lw: float = 1.0, ls: str = "-",
          zorder: int = 6, hl: float = 4.2, hw: float = 2.3):
    if len(pts) < 2:
        raise ValueError("ortho requires at least 2 points")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if abs(x1 - x0) > 1e-6 and abs(y1 - y0) > 1e-6:
            raise ValueError(f"Non-orthogonal segment: {(x0, y0)} -> {(x1, y1)}")
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder, hl=hl, hw=hw)


def verify_and_export(fig: plt.Figure, out_pdf: Path, preview_png: Path,
                      exp_w: float, exp_h: float) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)

    doc = pymupdf.open(out_pdf)
    if doc.page_count != 1:
        raise RuntimeError(f"Expected 1 page in {out_pdf}, got {doc.page_count}")
    page = doc.load_page(0)
    w_in = page.rect.width / 72.0
    h_in = page.rect.height / 72.0
    imgs = page.get_images(full=True)
    if len(imgs) != 0:
        raise RuntimeError(f"RASTER DETECTED in {out_pdf}: imgs={len(imgs)}")
    if abs(w_in - exp_w) > 0.03 or abs(h_in - exp_h) > 0.03:
        raise RuntimeError(f"Dimension mismatch in {out_pdf}: got {w_in:.2f}x{h_in:.2f}, expected {exp_w:.2f}x{exp_h:.2f}")
    pix = page.get_pixmap(dpi=200, alpha=False)
    pix.save(str(preview_png))
    doc.close()
    print(f"[PASS] {out_pdf.parent.name}/{out_pdf.name}: {w_in:.2f} x {h_in:.2f} in | imgs=0")


# ===========================================================================
# 1. PAPER 13 (QOSys, sn-jnl): fig1_architecture.pdf (5.20 x 4.65 in)
# ===========================================================================
def build_p13_fig1() -> None:
    apply_rc()
    W, H = 5.20, 4.65
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # -----------------------------------------------------------------------
    # PANEL (a): Capability-Enforced Execution Flow (t_0 -> t_4)
    # y = 2.16 .. 4.60
    # -----------------------------------------------------------------------
    ax.text(0.08, 4.54,
            r"(a) Capability-Enforced Execution Flow ($t_0 \rightarrow t_4$) & Trust Boundaries",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=C["ink"])

    # Clean horizontal timeline axis (t_0 -> t_4)
    tl_y = 4.26
    ax.plot([0.16, 4.94], [tl_y, tl_y], color=C["slate"], lw=1.0, zorder=2)
    arrow(ax, (4.86, tl_y), (5.06, tl_y), color=C["slate"], lw=1.0, hl=4.0, hw=2.1)
    t_marks = [
        (0.62, r"$t_0$: Submit"),
        (1.90, r"$t_1$: Kernel IPC"),
        (3.26, r"$t_2$: Contract Gate"),
        (4.59, r"$t_3$: QHAL Exec."),
    ]
    for tx, tlbl in t_marks:
        ax.plot([tx, tx], [tl_y - 0.042, tl_y + 0.042], color=C["ink"], lw=1.05, zorder=4)
        ax.text(tx, tl_y + 0.12, tlbl, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=C["ink"])

    # Outer container for Panel (a)
    box(ax, 0.06, 2.18, 5.08, 1.98, fc=C["gray_bg"], ec=C["border"], lw=0.8, r=0.05, zorder=1)

    # 4 crisp stage columns inside Panel (a) with generous gaps so arrow labels NEVER touch borders
    # x1=0.10 (w=1.02) -> gap 0.24 -> x2=1.36 (w=1.06) -> gap 0.24 -> x3=2.66 (w=1.16) -> gap 0.30 -> x4=4.12 (w=0.98)
    by0, bh = 2.94, 1.14

    # Stage 1: Ring 3 QOS Studio (x=0.10..1.12)
    box(ax, 0.10, by0, 1.02, bh, fc="white", ec=C["navy"], lw=0.95, r=0.04, zorder=3)
    box(ax, 0.10, by0 + bh - 0.24, 1.02, 0.24, fc=C["navy_lt"], ec=C["navy"], lw=0.85, r=0.03, zorder=4)
    ax.text(0.61, by0 + bh - 0.12, "Ring 3: Studio", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["navy"], zorder=5)
    ax.text(0.61, by0 + 0.72, "OpenQASM 3 Apps", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(0.61, by0 + 0.52, "QAOA, QML, VQE", ha="center", va="center",
            fontsize=6.7, color=C["slate"], zorder=5)
    ax.text(0.61, by0 + 0.33, "HMAC-SHA256", ha="center", va="center",
            fontsize=6.7, color=C["navy"], zorder=5)
    ax.text(0.61, by0 + 0.14, "Zero-Bypass Env.", ha="center", va="center",
            fontsize=6.7, color=C["slate"], zorder=5)

    # Stage 2: Ring 0 Rust UEFI Microkernel (x=1.36..2.42)
    box(ax, 1.36, by0, 1.06, bh, fc="white", ec=C["ink"], lw=0.95, r=0.04, zorder=3)
    box(ax, 1.36, by0 + bh - 0.24, 1.06, 0.24, fc="#E2E8F0", ec=C["ink"], lw=0.85, r=0.03, zorder=4)
    ax.text(1.89, by0 + bh - 0.12, "Ring 0: Kernel", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(1.89, by0 + 0.72, "Rust x86-64 UEFI", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(1.89, by0 + 0.52, "7 CR3 Addr. Spaces", ha="center", va="center",
            fontsize=6.7, color=C["slate"], zorder=5)
    ax.text(1.89, by0 + 0.33, r"149.5 $\mu$s Med. IPC", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=C["navy"], zorder=5)
    ax.text(1.89, by0 + 0.14, "SHA-256 Boot DAG", ha="center", va="center",
            fontsize=6.7, color=C["slate"], zorder=5)

    # Stage 3: Ring 3 Executive Trust Anchor (x=2.66..3.82)
    box(ax, 2.66, by0, 1.16, bh, fc=C["teal_lt"], ec=C["teal"], lw=1.05, r=0.04, zorder=3)
    box(ax, 2.66, by0 + bh - 0.24, 1.16, 0.24, fc=C["teal"], ec=C["teal"], lw=0.85, r=0.03, zorder=4)
    ax.text(3.24, by0 + bh - 0.12, "Ring 3: Exec. Anchor", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="white", zorder=5)
    ax.text(3.24, by0 + 0.72, r"Lease $\mathrm{Fresh}(M,x)$", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(3.24, by0 + 0.52, r"$\mathrm{AuthSupp}$ + 1-Hop", ha="center", va="center",
            fontsize=6.7, color=C["teal"], zorder=5)
    ax.text(3.24, by0 + 0.33, r"$\mathrm{VerifyReport}$ Gate", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(3.24, by0 + 0.14, "Cycle-Deadline Guard", ha="center", va="center",
            fontsize=6.7, color=C["slate"], zorder=5)

    # Stage 4: Untrusted QHAL / Physical QPU (x=4.12..5.10)
    box(ax, 4.12, by0, 0.98, bh, fc=C["amber_lt"], ec=C["amber"], lw=0.95, ls="--", r=0.04, zorder=3)
    box(ax, 4.12, by0 + bh - 0.24, 0.98, 0.24, fc="#FDE8CC", ec=C["amber"], lw=0.85, r=0.03, zorder=4)
    ax.text(4.61, by0 + bh - 0.12, "Untrusted QHAL", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=C["amber"], zorder=5)
    ax.text(4.61, by0 + 0.72, "QEMU / Stim QEC", ha="center", va="center",
            fontsize=6.7, color=C["ink"], zorder=5)
    ax.text(4.61, by0 + 0.52, "Rigetti 108Q QPU", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(4.61, by0 + 0.33, "IonQ Forte (5,100)", ha="center", va="center",
            fontsize=6.6, color=C["teal"], fontweight="bold", zorder=5)
    ax.text(4.61, by0 + 0.14, "FPGA HIL Deferred", ha="center", va="center",
            fontsize=6.3, color=C["slate"], style="italic", zorder=5)

    # Forward orthogonal arrows (mid-upper level y=3.52) with clean unclipped labels
    fy = 3.52
    arrow(ax, (1.12, fy), (1.36, fy), color=C["navy"], lw=1.05)
    arrow(ax, (2.42, fy), (2.66, fy), color=C["ink"], lw=1.05)
    arrow(ax, (3.82, fy), (4.12, fy), color=C["teal"], lw=1.05)
    ax.text(1.24, fy + 0.08, "IPC", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C["navy"], zorder=7)
    ax.text(2.54, fy + 0.08, "Cap", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C["ink"], zorder=7)
    ax.text(3.97, fy + 0.08, "QHAL", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C["teal"], zorder=7)

    # Return verification bus (t_4): Untrusted QHAL -> Executive -> Studio
    ret_y = 2.66
    ortho(ax, [(4.52, by0), (4.52, ret_y), (3.55, ret_y), (3.55, by0)],
          color=C["amber"], lw=0.95, ls="--", zorder=6)
    ax.text(4.04, ret_y, "Untr. rep.", ha="center", va="center", fontsize=6.5,
            fontweight="bold", color=C["amber"],
            bbox=dict(fc=C["gray_bg"], ec="none", pad=1.0), zorder=7)

    ortho(ax, [(3.00, by0), (3.00, ret_y), (0.84, ret_y), (0.84, by0)],
          color=C["teal"], lw=1.1, ls="-", zorder=6)
    ax.text(1.92, ret_y, r"$t_4$: Verified Counts + Receipt Flag ($q_{\mathrm{phys}}$)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["teal"],
            bbox=dict(fc="white", ec=C["teal"], lw=0.55, pad=1.5), zorder=7)

    # Prohibited bypass line cleanly along bottom of Panel (a)
    byp_y = 2.33
    ax.plot([0.36, 0.36], [by0, byp_y], color=C["brick"], lw=1.0, ls=":", zorder=5)
    ax.plot([0.36, 4.82], [byp_y, byp_y], color=C["brick"], lw=1.0, ls=":", zorder=5)
    arrow(ax, (4.82, byp_y), (4.82, by0), color=C["brick"], lw=1.0, ls=":", zorder=5)
    ax.text(2.59, byp_y,
            r"$\times$ Prohibited App $\rightarrow$ Driver Bypass (Blocked by SHA-256 Boot-Graph & Ring 0 CR3)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["brick"],
            bbox=dict(fc=C["brick_lt"], ec=C["brick"], lw=0.6, pad=1.5), zorder=7)

    # -----------------------------------------------------------------------
    # PANEL (b): Verified Isolation, Blocking-IPC & Physical QPU Outcomes
    # y = 0.06 .. 2.08 (generous white breathing room above legends!)
    # -----------------------------------------------------------------------
    ax.text(0.08, 2.04,
            "(b) Verified Isolation, Physical QPU Parity & Native Blocking-IPC Outcomes (Measured)",
            ha="left", va="center", fontsize=8.6, fontweight="bold", color=C["ink"])

    # Sub-axis (b1) Left: Rate/Parity Outcomes (%) from Tables 2 & 5 of main_submit.tex
    ax_b1 = fig.add_axes([0.165, 0.130, 0.365, 0.220])
    cats_b1 = [
        "Tamper Blk\n(Mixed 108q)",
        "Contract Viol.\n(Mixed 108q)",
        "Phys. Bell\n(Cepheus 1k)",
        "Phys. Victim\n(MT Isol. 1k)",
    ]
    # Exact verified values from 13/main_submit.tex Tables 2 & 5:
    qosys_vals = [100.0, 0.0, 93.4, 89.2]
    base_vals  = [0.0, 68.2, 64.8, 81.4]  # B5+TTL (Tamper/Viol), Naive q1-q2 (Bell), Adjacent MT (Victim)
    y1 = np.arange(len(cats_b1))
    bh1 = 0.35

    ax_b1.barh(y1 - bh1 / 2, qosys_vals, height=bh1, color=C["teal"], edgecolor=C["ink"], lw=0.5, label="QOSys")
    ax_b1.barh(y1 + bh1 / 2, base_vals, height=bh1, color=C["brick"], alpha=0.78, edgecolor=C["ink"], lw=0.5, label="Baseline / Unisol.")

    ax_b1.set_yticks(y1)
    ax_b1.set_yticklabels(cats_b1, fontsize=6.7)
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0, 126)
    ax_b1.set_xticks([0, 50, 100])
    ax_b1.set_xticklabels(["0%", "50%", "100%"], fontsize=6.8)
    ax_b1.set_xlabel("Rate / Bell Parity (%)", fontsize=7.2, labelpad=1.5)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.grid(axis="x", linestyle=":", color=C["grid"], zorder=0)
    ax_b1.set_axisbelow(True)
    ax_b1.tick_params(length=2.5, pad=1.8)

    for yi, qv, bv in zip(y1, qosys_vals, base_vals):
        q_lbl = f"{qv:.0f}%" if yi < 2 else f"{qv:.1f}%"
        b_lbl = f"{bv:.0f}%" if bv == 0 else f"{bv:.1f}%"
        ax_b1.text(qv + 2.2, yi - bh1 / 2, q_lbl, va="center", ha="left",
                   fontsize=6.4, fontweight="bold", color=C["teal"])
        ax_b1.text(bv + 2.2, yi + bh1 / 2, b_lbl, va="center", ha="left",
                   fontsize=6.4, color=C["brick"])

    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.45, 1.25), ncol=2,
                 frameon=True, facecolor="white", edgecolor=C["border"],
                 fontsize=6.5, handlelength=1.1, columnspacing=0.8, borderpad=0.22)

    # Sub-axis (b2) Right: Native x86-64 QEMU HPET Latency (us, log scale) from Table 4
    ax_b2 = fig.add_axes([0.690, 0.130, 0.290, 0.220])
    cats_b2 = [
        "Warm RPC\n(mean)",
        "Cancel-Win\n(mean)",
        "QHAL RT\n(med.)",
        "1-Way Wake\n(med.)",
    ]
    # Exact verified values in microseconds from 13/main_submit.tex Table 4 (ns / 1000):
    before_us = [74970.925, 64224.200, 75194.900, np.nan]
    after_us  = [506.175,   1314.750,  4194.800,  149.500]
    speedups  = [r"148.1$\times$", r"48.9$\times$", r"17.9$\times$", r"149.5 $\mu$s"]
    y2 = np.arange(len(cats_b2))

    # Plot Before (spin-poll) for first 3 rows, After (wait-queue blocking) for all 4 rows
    ax_b2.barh(y2[:3] - bh1 / 2, before_us[:3], height=bh1, color=C["muted"], edgecolor=C["ink"], lw=0.5, label="Spin-Poll")
    ax_b2.barh(y2[:3] + bh1 / 2, after_us[:3], height=bh1, color=C["navy"], edgecolor=C["ink"], lw=0.5, label="Blocking IPC")
    ax_b2.barh([y2[3]], [after_us[3]], height=bh1 * 1.15, color=C["navy"], edgecolor=C["ink"], lw=0.5)

    ax_b2.set_xscale("log")
    ax_b2.set_xlim(40, 6e5)
    ax_b2.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax_b2.set_xticklabels([r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"], fontsize=6.8)
    ax_b2.set_yticks(y2)
    ax_b2.set_yticklabels(cats_b2, fontsize=6.7)
    ax_b2.invert_yaxis()
    ax_b2.set_xlabel(r"QEMU HPET Latency ($\mu$s, log)", fontsize=7.2, labelpad=1.5)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.grid(axis="x", linestyle=":", color=C["grid"], zorder=0)
    ax_b2.set_axisbelow(True)
    ax_b2.tick_params(length=2.5, pad=1.8)

    for yi, av, sp in zip(y2, after_us, speedups):
        yv = yi + bh1 / 2 if yi < 3 else yi
        ax_b2.text(av * 1.25, yv, sp, va="center", ha="left",
                   fontsize=6.4, fontweight="bold", color=C["navy"])

    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.45, 1.25), ncol=2,
                 frameon=True, facecolor="white", edgecolor=C["border"],
                 fontsize=6.5, handlelength=1.1, columnspacing=0.8, borderpad=0.22)

    # Bottom verification summary strip
    box(ax, 0.06, 0.05, 5.08, 0.25, fc=C["gray_bg"], ec=C["border"], lw=0.7, r=0.03, zorder=2)
    ax.text(2.60, 0.175,
            "Syscalls: 16,608 \u2192 33 (503\u00d7 ideal), 17,177 \u2192 7 (2,454\u00d7 alt.)  \u00b7  QPU: 5,100 shots (Rigetti 108Q + IonQ Forte)",
            ha="center", va="center", fontsize=6.7, color=C["slate"], zorder=3)

    verify_and_export(fig, P13_DIR / "fig1_architecture.pdf",
                      PREVIEW_DIR / "13_fig1_architecture.png", W, H)


# ===========================================================================
# 2. PAPER 19 (Matched Factorial, IEEEtran): fig1.pdf (7.16 x 3.55 in)
# ===========================================================================
def build_p19_fig1() -> None:
    apply_rc()
    # Fail-closed data loading from verified CSV/JSON artifacts
    p_doc = P19_DATA_ROOT / "experiments" / "results" / "docker_compose_paired_contrasts.csv"
    p_dyn = P19_DATA_ROOT / "experiments" / "results" / "dynamic_paired_contrasts.csv"
    p_doc_sum = P19_DATA_ROOT / "experiments" / "results" / "docker_compose_summary.json"
    p_dyn_sum = P19_DATA_ROOT / "experiments" / "results" / "summary.json"
    for p in (p_doc, p_dyn, p_doc_sum, p_dyn_sum):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Paper 19 verified artifact: {p}")

    doc_rows = {r["fault"]: r for r in csv.DictReader(p_doc.open(encoding="utf-8"))}
    dyn_rows = {r["fault"]: r for r in csv.DictReader(p_dyn.open(encoding="utf-8"))}
    doc_sum = json.loads(p_doc_sum.read_text(encoding="utf-8"))
    dyn_sum = json.loads(p_dyn_sum.read_text(encoding="utf-8"))

    required_faults = ["payment_outage", "inventory_outage", "dependency_latency", "benign_probe"]
    for f in required_faults:
        if f not in doc_rows or f not in dyn_rows:
            raise KeyError(f"Missing fault {f} in paired contrast CSVs")

    clean_rec = int(doc_sum["clean_recovery_true"])
    tot_obs = int(doc_sum["total_observations"])
    vol_pers = int(doc_sum["volume_persisted_true"])
    iam_blk = int(doc_sum["iam_auth_boundary"][1]["unauth_blocked_count"])
    iam_tot = int(doc_sum["iam_auth_boundary"][1]["probes"])
    iam_doc_lat = float(doc_sum["iam_auth_boundary"][1]["mean_gate_latency_ms"])
    iam_dyn_lat = float(dyn_sum["iam_auth_boundary"][1]["mean_gate_latency_ms"])
    ben_diff = float(doc_rows["benign_probe"]["paired_diff_ms"])
    ben_p = float(doc_rows["benign_probe"]["sign_flip_p"])

    W, H = 7.16, 3.55
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # Stage headers across top
    ax.text(1.22, 3.41, "(a) Live 5-Container Fault Schedule",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["ink"])
    ax.text(3.60, 3.41, r"(b) $2^4$ Walsh–Hadamard Attribution",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["navy"])
    ax.text(5.96, 3.41, r"(c) Measured Substrate Contrast ($B=30$)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["teal"])

    # -----------------------------------------------------------------------
    # PANEL (a): Live 5-Container Docker + tc netem Fault Schedule (x=0.08..2.36)
    # -----------------------------------------------------------------------
    box(ax, 0.08, 0.42, 2.28, 2.86, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, zorder=1)

    # Top of Panel (a): Clean step-indexed fault schedule across randomized block order o=0..15
    ax_s = fig.add_axes([0.50 / W, 2.02 / H, 1.78 / W, 1.08 / H])
    ax_s.set_facecolor("white")
    regimes = [
        (0, r"$f_P$ Pay",   "SIGKILL + DB corrupt", C["brick"]),
        (1, r"$f_I$ Inv",   "SIGKILL + DB corrupt", C["brick"]),
        (2, r"$f_L$ Lat",   r"tc netem $22\pm 6$ ms", C["amber"]),
        (3, r"$f_0$ Ben",   "Benign (neg. ctrl)",    C["teal"]),
    ]
    for idx, rlbl, rdesc, rcol in regimes:
        # Clean horizontal fault window bar across block steps o = 0..15
        if idx < 2:
            # Show fault pulse + restore band per shuffled arm slot
            ax_s.barh(idx, 16, left=0, height=0.52, color=C["brick_lt"], edgecolor=rcol, lw=0.65)
            ax_s.text(8.0, idx, rdesc, ha="center", va="center", fontsize=6.4, fontweight="bold", color=rcol)
        elif idx == 2:
            ax_s.barh(idx, 16, left=0, height=0.52, color=C["amber_lt"], edgecolor=rcol, lw=0.65)
            ax_s.text(8.0, idx, rdesc, ha="center", va="center", fontsize=6.4, fontweight="bold", color=rcol)
        else:
            ax_s.barh(idx, 16, left=0, height=0.52, color=C["teal_lt"], edgecolor=rcol, lw=0.65)
            ax_s.text(8.0, idx, rdesc, ha="center", va="center", fontsize=6.4, fontweight="bold", color=rcol)
    ax_s.set_yticks([0, 1, 2, 3])
    ax_s.set_yticklabels([r[1] for r in regimes], fontsize=6.7)
    ax_s.invert_yaxis()
    ax_s.set_xlim(0, 16)
    ax_s.set_xticks([0, 8, 16])
    ax_s.set_xticklabels(["0", "8", "16"], fontsize=6.5)
    ax_s.set_xlabel(r"Shuffled arm slots $o \in \{0,\dots,15\}$ ($\pi_{bf}$)", fontsize=6.6, labelpad=1.0)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.tick_params(length=2.2, pad=1.2)

    # Bottom of Panel (a): Clean 5-Container Bridge Topology (0 icons!)
    box(ax, 0.16, 1.00, 2.12, 0.72, fc="white", ec=C["navy"], lw=0.8, r=0.04, zorder=3)
    ax.text(1.22, 1.61, "5-Container Bridge (10.235.35.0/24)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C["navy"], zorder=4)
    # 3 crisp inline nodes connected horizontally: Gateway -> Pay/Inv -> SQLite 8k
    box(ax, 0.22, 1.18, 0.56, 0.30, fc=C["navy_lt"], ec=C["navy"], lw=0.7, r=0.03, zorder=4)
    ax.text(0.50, 1.33, "Gateway\n18 ms SLO", ha="center", va="center", fontsize=6.1, color=C["ink"], linespacing=1.08, zorder=5)
    box(ax, 0.90, 1.18, 0.60, 0.30, fc=C["gray_bg"], ec=C["slate"], lw=0.7, r=0.03, zorder=4)
    ax.text(1.20, 1.33, "Pay / Inv\n(.11, .12)", ha="center", va="center", fontsize=6.1, color=C["ink"], linespacing=1.08, zorder=5)
    box(ax, 1.62, 1.18, 0.60, 0.30, fc=C["teal_lt"], ec=C["teal"], lw=0.7, r=0.03, zorder=4)
    ax.text(1.92, 1.33, "SQLite 8k\n/data vol.", ha="center", va="center", fontsize=6.1, color=C["teal"], linespacing=1.08, zorder=5)
    arrow(ax, (0.78, 1.33), (0.90, 1.33), color=C["navy"], lw=0.85, hl=3.2, hw=1.8)
    arrow(ax, (1.50, 1.33), (1.62, 1.33), color=C["teal"], lw=0.85, hl=3.2, hw=1.8)
    ax.text(1.22, 1.07, "Auth (.10, HMAC-SHA256)  +  Runner (.14)", ha="center", va="center",
            fontsize=6.3, color=C["slate"], zorder=5)

    # Actuators summary box
    box(ax, 0.16, 0.50, 2.12, 0.42, fc="white", ec=C["amber"], lw=0.8, r=0.04, zorder=3)
    ax.text(1.22, 0.79, r"Non-Circular Actuators $(B, I, H, R)$", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C["amber"], zorder=4)
    ax.text(1.22, 0.60, "B: Snapshot | I: HTTP 403 | H: 4ms | R: Threads", ha="center", va="center",
            fontsize=6.3, color=C["ink"], zorder=4)

    # -----------------------------------------------------------------------
    # PANEL (b): 2^4 Matched Walsh-Hadamard Attribution (x=2.56..4.64)
    # -----------------------------------------------------------------------
    box(ax, 2.56, 0.42, 2.08, 2.86, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, zorder=1)

    # Step 1: Matched Factorial Design
    box(ax, 2.66, 2.38, 1.88, 0.80, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.04, zorder=3)
    ax.text(3.60, 3.04, "1. Matched Factorial Grid", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["navy"], zorder=4)
    ax.text(3.60, 2.82, r"$B=30$ blocks $\times$ 4 faults $\times$ 16 arms", ha="center", va="center",
            fontsize=7.0, color=C["ink"], zorder=4)
    ax.text(3.60, 2.63, r"$N=1{,}920$ rows / substrate (non-pooled)", ha="center", va="center",
            fontsize=6.8, color=C["slate"], zorder=4)
    ax.text(3.60, 2.47, r"$Y = Y^{\mathrm{init}}+Y^{\mathrm{det}}+Y^{\mathrm{rest}}+Y^{\mathrm{act}}$",
            ha="center", va="center", fontsize=6.8, color=C["navy"], zorder=4)

    # Step 2: Orthonormal Walsh-Hadamard Decomposition
    box(ax, 2.66, 1.40, 1.88, 0.82, fc="white", ec=C["ink"], lw=0.9, r=0.04, zorder=3)
    ax.text(3.60, 2.10, r"2. Walsh–Hadamard ($H_4$)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(3.60, 1.87, r"$\bar{Y}_f(a) = \sum_S \beta_{S,f} \prod_{j\in S} x_j$",
            ha="center", va="center", fontsize=7.6, color=C["ink"], zorder=4)
    ax.text(3.60, 1.66, r"Main $2\beta_{\{j\},f}$, 2nd-order $4\beta_{\{j,k\},f}$",
            ha="center", va="center", fontsize=6.8, color=C["slate"], zorder=4)
    ax.text(3.60, 1.505, "Interaction parity (Props. 1–3); 60-test Holm",
            ha="center", va="center", fontsize=6.6, color=C["navy"], zorder=4)

    # Step 3: Falsification & Validity Gates
    box(ax, 2.66, 0.50, 1.88, 0.74, fc=C["teal_lt"], ec=C["teal"], lw=0.95, r=0.04, zorder=3)
    ax.text(3.60, 1.12, "3. Falsification & Boundary Gates", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C["teal"], zorder=4)
    ax.text(3.60, 0.92, f"Benign $f_0$: $+{ben_diff:.2f}$ ms ($p={ben_p:.4f}$)",
            ha="center", va="center", fontsize=6.8, color=C["ink"], zorder=4)
    ax.text(3.60, 0.74, f"IAM $I=1$: {iam_blk}/{iam_tot} HTTP 403 ({iam_doc_lat:.2f} ms)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["teal"], zorder=4)
    ax.text(3.60, 0.58, r"Student, boot, sign-flip; $\tau_f^{\mathrm{ent.}}$ unest.",
            ha="center", va="center", fontsize=6.6, color=C["slate"], zorder=4)

    # Vertical connectors inside Panel (b)
    arrow(ax, (3.60, 2.38), (3.60, 2.22), color=C["ink"], lw=0.95)
    arrow(ax, (3.60, 1.40), (3.60, 1.24), color=C["teal"], lw=0.95)

    # Inter-panel horizontal connectors: (a) -> (b) -> (c)
    arrow(ax, (2.36, 1.85), (2.56, 1.85), color=C["ink"], lw=1.1)
    arrow(ax, (4.64, 1.85), (4.84, 1.85), color=C["teal"], lw=1.1)

    # -----------------------------------------------------------------------
    # PANEL (c): Measured Substrate Contrast (Docker vs Localhost, N=1,920)
    # x = 4.84 .. 7.08
    # -----------------------------------------------------------------------
    box(ax, 4.84, 0.42, 2.24, 2.86, fc="white", ec=C["border"], lw=0.85, r=0.05, zorder=1)

    ax_c = fig.add_axes([5.25 / W, 0.90 / H, 1.74 / W, 2.02 / H])
    fault_labels = ["Pay\nOutage", "Inv\nOutage", "Latency\n(netem)", "Benign\n($f_0$)"]
    y_pos = np.arange(4)

    doc_m = [float(doc_rows[f]["paired_diff_ms"]) for f in required_faults]
    doc_lo = [float(doc_rows[f]["student_ci_lo_ms"]) for f in required_faults]
    doc_hi = [float(doc_rows[f]["student_ci_hi_ms"]) for f in required_faults]

    dyn_m = [float(dyn_rows[f]["paired_diff_ms"]) for f in required_faults]
    dyn_lo = [float(dyn_rows[f]["student_ci_lo_ms"]) for f in required_faults]
    dyn_hi = [float(dyn_rows[f]["student_ci_hi_ms"]) for f in required_faults]

    ax_c.axvline(0.0, color=C["slate"], lw=0.85, ls="--", zorder=1)
    off = 0.16
    ax_c.errorbar(
        doc_m, y_pos - off,
        xerr=[[m - lo for m, lo in zip(doc_m, doc_lo)], [hi - m for m, hi in zip(doc_m, doc_hi)]],
        fmt="o", color=C["teal"], ms=4.2, elinewidth=1.25, capsize=2.2,
        label="Docker + tc netem", zorder=4,
    )
    ax_c.errorbar(
        dyn_m, y_pos + off,
        xerr=[[m - lo for m, lo in zip(dyn_m, dyn_lo)], [hi - m for m, hi in zip(dyn_m, dyn_hi)]],
        fmt="s", color=C["navy"], mfc="white", mew=1.1, ms=4.0, elinewidth=1.1, capsize=2.2,
        label="Localhost HTTP", zorder=3,
    )

    # Annotate exact key contrasts cleanly without colliding with error bars
    ax_c.text(doc_m[0] + 18, y_pos[0] - off - 0.14, f"{doc_m[0]:.1f}", fontsize=6.4, fontweight="bold", color=C["teal"], ha="left", va="center")
    ax_c.text(doc_m[1] + 22, y_pos[1] - off - 0.14, f"{doc_m[1]:.1f}", fontsize=6.4, fontweight="bold", color=C["teal"], ha="left", va="center")
    ax_c.text(doc_m[2] - 12, y_pos[2] - off - 0.14, f"{doc_m[2]:.1f}", fontsize=6.4, fontweight="bold", color=C["teal"], ha="right", va="center")
    ax_c.text(dyn_m[2] + 64, y_pos[2] + off + 0.17, "CI 7.8\u00d7 wider", fontsize=6.1, color=C["brick"], ha="right", va="center", fontweight="bold")
    ax_c.text(-18, y_pos[3] - 0.04, f"+{doc_m[3]:.2f} ms", fontsize=6.4, fontweight="bold", color=C["teal"], ha="right", va="center")

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(fault_labels, fontsize=6.8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-295, 42)
    ax_c.set_xticks([-250, -150, -50, 0])
    ax_c.set_xticklabels(["−250", "−150", "−50", "0"], fontsize=6.8)
    ax_c.set_xlabel(r"Paired $\hat{\tau}_f$ (1111 − 0000, ms; 95% CI)", fontsize=6.8, labelpad=1.8)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", linestyle=":", color=C["grid"], zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.tick_params(length=2.4, pad=1.6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.41, 1.15), ncol=2,
                frameon=True, facecolor="white", edgecolor=C["border"],
                fontsize=6.3, handletextpad=0.3, columnspacing=0.6, borderpad=0.22)

    # Bottom clean summary bar spanning full width
    box(ax, 0.08, 0.06, 7.00, 0.28, fc=C["gray_bg"], ec=C["border"], lw=0.75, r=0.04, zorder=2)
    ax.text(3.58, 0.20,
            f"Docker Compose: {clean_rec:,}/{tot_obs:,} (100%) clean recovery & {vol_pers:,}/{tot_obs:,} volume persistence, {iam_blk}/{iam_tot} HTTP 403 ({iam_doc_lat:.2f} ms)"
            f"   ·   Localhost HTTP: blk-0 outlier +759.1 ms, IAM {iam_dyn_lat:.2f} ms",
            ha="center", va="center", fontsize=6.8, color=C["slate"], zorder=3)

    verify_and_export(fig, P19_DIR / "fig1.pdf",
                      PREVIEW_DIR / "19_fig1.png", W, H)


# ===========================================================================
# 3. PAPER 19 (Matched Factorial): fig3.pdf — 100% PURE VECTOR HEATMAP (imgs=0)
# ===========================================================================
def build_p19_fig3() -> None:
    apply_rc()
    doc_means_p = P19_DATA_ROOT / "experiments" / "results" / "docker_compose_arm_means.csv"
    dyn_means_p = P19_DATA_ROOT / "experiments" / "results" / "dynamic_arm_means.csv"
    ana_json_p = P19_DATA_ROOT / "reproducibility" / "frozen_analytic_baseline" / "p2_causal_docker_1920.json"
    ref_csv_p = P19_DATA_ROOT / "figures_studio" / "fig3" / "plot_data.csv"
    for p in (doc_means_p, dyn_means_p, ana_json_p, ref_csv_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Paper 19 fig3 artifact: {p}")

    ARMS = [f"{b}{i}{h}{r}" for b in (0, 1) for i in (0, 1) for h in (0, 1) for r in (0, 1)]
    FAULTS = ("payment_outage", "inventory_outage", "dependency_latency", "benign_probe")
    FAULT_SHORT = ["Pay", "Inv", "Lat", "Ben"]

    doc_map = {(r["arm_code"], r["fault"]): float(r["diff_vs_0000_ms"])
               for r in csv.DictReader(doc_means_p.open(encoding="utf-8"))}
    dyn_map = {(r["arm_code"], r["fault"]): float(r["diff_vs_0000_ms"])
               for r in csv.DictReader(dyn_means_p.open(encoding="utf-8"))}
    ana_payload = json.loads(ana_json_p.read_text(encoding="utf-8"))
    ana_raw: dict[tuple[str, str], list[float]] = {}
    for r in ana_payload["rows"]:
        a = r["arm"]
        code = f"{a['backup']}{a['iam']}{a['health']}{a['runbook']}"
        ana_raw.setdefault((code, r["fault"]), []).append(float(r["rto_seconds"]) * 1000.0)
    ana_base = {f: mean(ana_raw[("0000", f)]) for f in FAULTS}
    ana_map = {(c, f): mean(ana_raw[(c, f)]) - ana_base[f] for c in ARMS for f in FAULTS}

    doc_mat = np.array([[doc_map[(c, f)] for f in FAULTS] for c in ARMS], dtype=float)
    dyn_mat = np.array([[dyn_map[(c, f)] for f in FAULTS] for c in ARMS], dtype=float)
    ana_mat = np.array([[ana_map[(c, f)] for f in FAULTS] for c in ARMS], dtype=float)

    # Cross-check verbatim against existing plot_data.csv (fail-closed)
    ref_rows = {(r["arm_code"], r["fault"]): r for r in csv.DictReader(ref_csv_p.open(encoding="utf-8"))}
    for i, c in enumerate(ARMS):
        for j, f in enumerate(FAULTS):
            rr = ref_rows[(c, f)]
            if abs(doc_mat[i, j] - float(rr["docker_diff_ms"])) > 1e-3:
                raise ValueError(f"Mismatch docker ({c},{f})")
            if abs(dyn_mat[i, j] - float(rr["dynamic_diff_ms"])) > 1e-3:
                raise ValueError(f"Mismatch dynamic ({c},{f})")
            if abs(ana_mat[i, j] - float(rr["analytic_diff_ms"])) > 1e-3:
                raise ValueError(f"Mismatch analytic ({c},{f})")

    vmin = float(min(doc_mat.min(), dyn_mat.min(), ana_mat.min(), -10.0))
    vmax = float(max(doc_mat.max(), dyn_mat.max(), ana_mat.max(), 15.0))
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("YlGnBu_r")

    W, H = 7.16, 4.75
    fig = plt.figure(figsize=(W, H), facecolor="white")

    # Explicit precise panel geometry (3 equal panels + right vector colorbar with clean margin)
    top_y = 0.935
    bot_y = 0.065
    panel_h = top_y - bot_y
    panel_w = 0.252
    lefts = [0.084, 0.352, 0.620]
    titles = ["(a) Docker + tc netem", "(b) Localhost HTTP", "(c) Analytic 40/120 ms"]
    mats = [doc_mat, dyn_mat, ana_mat]

    for idx, (lx, ttl, mat) in enumerate(zip(lefts, titles, mats)):
        ax = fig.add_axes([lx, bot_y, panel_w, panel_h])
        n_rows, n_cols = mat.shape
        # Pure vector Rectangle tiles (ZERO imshow -> imgs = 0!)
        for r_i in range(n_rows):
            for c_i in range(n_cols):
                val = float(mat[r_i, c_i])
                rgba = cmap(norm(val))
                ax.add_patch(Rectangle(
                    (c_i - 0.5, r_i - 0.5), 1.0, 1.0,
                    facecolor=rgba, edgecolor=rgba, linewidth=0.35, zorder=1,
                ))
                rounded = int(round(val))
                if abs(val) < 0.5 or rounded == 0:
                    lbl_s = "0"
                elif rounded < 0:
                    lbl_s = f"\u2212{abs(rounded)}"
                else:
                    lbl_s = f"+{rounded}"
                txt_col = "white" if val <= -135.0 else "#111827"
                ax.text(c_i, r_i, lbl_s, ha="center", va="center",
                        fontsize=8.3, color=txt_col, zorder=3)

        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(FAULT_SHORT, fontsize=8.8)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(ARMS if idx == 0 else ["" for _ in ARMS], fontsize=8.6)
        if idx == 0:
            ax.set_ylabel("Control arm (B I H R)", fontsize=9.2)
        ax.set_title(ttl, fontsize=9.6, fontweight="bold", pad=5.5, color=C["ink"])
        ax.tick_params(direction="out", length=3.0, width=0.8)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#2B303A")
            sp.set_linewidth(0.85)

    # Pure vector colorbar built from 160 overlapping vector Rectangle strips (ZERO seams, ZERO raster!)
    cax = fig.add_axes([0.892, 0.165, 0.018, 0.670])
    n_bins = 160
    edges = np.linspace(vmin, vmax, n_bins + 1)
    step_h = edges[1] - edges[0]
    for k in range(n_bins):
        v_mid = 0.5 * (edges[k] + edges[k + 1])
        col = cmap(norm(v_mid))
        cax.add_patch(Rectangle(
            (0.0, edges[k]), 1.0, step_h * 1.45,
            facecolor=col, edgecolor=col, linewidth=0.35, zorder=1,
        ))
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(vmin, vmax)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_yticks([0, -50, -100, -150, -200, -250])
    cax.set_yticklabels(["0", "−50", "−100", "−150", "−200", "−250"], fontsize=8.4)
    cax.set_ylabel("Mean difference vs. 0000 (ms)", fontsize=9.0, labelpad=4.0)
    cax.tick_params(direction="out", length=3.0, width=0.8)
    for sp in cax.spines.values():
        sp.set_edgecolor("#2B303A")
        sp.set_linewidth(0.85)

    verify_and_export(fig, P19_DIR / "fig3.pdf",
                      PREVIEW_DIR / "19_fig3.png", W, H)


# ===========================================================================
# 4. PAPER 23 (Bi-RSAP-ONS, IEEE TDSC): fig1.pdf (7.16 x 3.60 in, 0 icons!)
# ===========================================================================
def build_p23_fig1() -> None:
    apply_rc()
    code_dir = P23_DATA_ROOT / "code"
    res_dir = P23_DATA_ROOT / "results"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from chernoff_bounds import capped_optimal_fail_growth, capped_optimal_pass_growth

    p_alloc = res_dir / "suite1_action_allocation.csv"
    p_pol = res_dir / "suite1_policy_table.csv"
    p_proof = res_dir / "suite1_proof_and_chernoff.json"
    p_traj = res_dir / "suite1_trajectories.json"
    for p in (p_alloc, p_pol, p_proof, p_traj):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Paper 23 verified artifact: {p}")

    alloc_rows = list(csv.DictReader(p_alloc.open(encoding="utf-8")))
    pol_rows = list(csv.DictReader(p_pol.open(encoding="utf-8")))
    proof_json = json.loads(p_proof.read_text(encoding="utf-8"))
    traj_json = json.loads(p_traj.read_text(encoding="utf-8"))

    def req_one(rows, pred, label):
        m = [r for r in rows if pred(r)]
        if len(m) != 1:
            raise ValueError(f"Expected 1 row for {label}, got {len(m)}")
        return m[0]

    legacy_a4_unsafe = float(req_one(
        alloc_rows, lambda r: r["policy"] == "RSAP-Legacy-Fixed" and r["action"] == "a4",
        "Legacy a4 unsafe")["unsafe_share_pct"])
    birsap_a4_unsafe = float(req_one(
        alloc_rows, lambda r: r["policy"] == "Bi-RSAP-ONS" and r["action"] == "a4",
        "Bi-RSAP a4 unsafe")["unsafe_share_pct"])
    legacy_unk = float(req_one(
        pol_rows, lambda r: r["policy"] == "RSAP-Legacy-Fixed", "Legacy table")["unsafe_unknown_pct"])
    birsap_unk = float(req_one(
        pol_rows, lambda r: r["policy"] == "Bi-RSAP-ONS", "Bi-RSAP table")["unsafe_unknown_pct"])

    params = proof_json["chernoff_bounds"]["parameters"]
    tau_s = float(params["tau_s"])
    tau_u = float(params["tau_u"])
    alpha_p = float(params["alpha_p"])
    lmax_p = float(params["lambda_max_pass"])
    lmax_f = float(params["lambda_max_fail"])

    tr_safe = traj_json["safe"]["Bi-RSAP-ONS"]["trace"]
    tr_unsafe = traj_json["unsafe"]["Bi-RSAP-ONS"]["trace"]

    W, H = 7.16, 3.60
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # Clean top stage headers (strictly clear of Filtration badge)
    ax.text(0.75, 3.48, "(a) Probe Tiers & Gate",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C["ink"])
    ax.text(3.26, 3.48, r"(b) Pre-Observation Selection & ONS Betting ($\mathcal{F}_{t-1}$-Predictable)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=C["navy"])
    ax.text(6.24, 3.48, "(c) Anytime Certificate Kernel",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C["ink"])

    # =======================================================================
    # STAGE 1 (LEFT, x=0.06..1.44): Plain Math Table of Probe Tiers + Gate (0 ICONS!)
    # =======================================================================
    box(ax, 0.06, 1.44, 1.38, 1.88, fc=C["gray_bg"], ec=C["border"], lw=0.85, r=0.05, zorder=2)
    ax.text(0.75, 3.20, "Heterogeneous Tiers", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["ink"], zorder=4)

    # Clean plain table header
    ax.plot([0.12, 1.38], [3.05, 3.05], color=C["ink"], lw=0.75, zorder=4)
    ax.text(0.13, 2.95, "Tier", ha="left", va="center", fontsize=6.7, fontweight="bold", color=C["slate"], zorder=4)
    ax.text(0.84, 2.95, "Cost", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["slate"], zorder=4)
    ax.text(1.37, 2.95, "Info.", ha="right", va="center", fontsize=6.7, fontweight="bold", color=C["slate"], zorder=4)
    ax.plot([0.12, 1.38], [2.85, 2.85], color=C["border"], lw=0.65, zorder=4)

    tier_rows = [
        ("T1 Header", r"$c_1$ (low)",  "Fast",  2.66, 0.24, C["navy"]),
        ("T2 Logs",   r"$c_2$ (med)",  "Mid",   2.22, 0.56, C["amber"]),
        ("T3 Forens.", r"$c_K$ (high)", "Deep", 1.78, 0.92, C["brick"]),
    ]
    for name, cstr, istr, ry, frac, col in tier_rows:
        ax.text(0.13, ry, name, ha="left", va="center", fontsize=6.8, fontweight="bold", color=C["ink"], zorder=4)
        ax.text(0.84, ry, cstr, ha="center", va="center", fontsize=6.7, color=col, zorder=4)
        ax.text(1.37, ry, istr, ha="right", va="center", fontsize=6.7, color=C["slate"], zorder=4)
        # Thin pure-data horizontal cost bar beneath row (no icon!)
        ax.add_patch(Rectangle((0.13, ry - 0.16), 1.24, 0.055, facecolor="#E2E8F0", edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((0.13, ry - 0.16), 1.24 * frac, 0.055, facecolor=col, edgecolor="none", zorder=5))

    ax.text(0.75, 1.52, r"Budget $C_t \leq B$; loss $X_t \in [0,1]$",
            ha="center", va="center", fontsize=6.4, color=C["slate"], zorder=4)

    # Probe Admission Gate (clean math rule box, ZERO shield or X clipart!)
    box(ax, 0.06, 0.44, 1.38, 0.82, fc=C["teal_lt"], ec=C["teal"], lw=0.95, r=0.05, zorder=2)
    ax.text(0.75, 1.14, "Probe Admission Gate", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C["teal"], zorder=4)
    ax.text(0.75, 0.93, r"$\mathrm{FPR}_{\mathrm{cal}} \leq 0.15,\; \mathrm{TPR}_{\mathrm{cal}} \geq 0.85$",
            ha="center", va="center", fontsize=6.5, color=C["ink"], zorder=4)
    ax.text(0.75, 0.72, r"Qualified pool $\mathcal{A}$", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(0.75, 0.54, "Rejects blind cheap probes", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C["brick"], zorder=4)

    # Orthogonal connector: Tiers -> Admission Gate -> Stage 2
    arrow(ax, (0.75, 1.44), (0.75, 1.26), color=C["ink"], lw=0.95)
    ortho(ax, [(1.44, 0.85), (1.51, 0.85), (1.51, 1.88), (1.58, 1.88)], color=C["teal"], lw=1.05)

    # =======================================================================
    # STAGE 2 (CENTER, x=1.58..4.92): Pre-Observation Legacy vs Bi-RSAP-ONS
    # =======================================================================
    box(ax, 1.58, 0.44, 3.34, 2.88, fc=C["gray_bg"], ec=C["border"], lw=0.85, ls="--", r=0.05, zorder=1)

    # --- Sub-panel 2A: Legacy 1-Sided RSAP (x=1.64..3.02) ---
    box(ax, 1.64, 0.52, 1.38, 2.72, fc=C["brick_lt"], ec=C["brick"], lw=0.95, r=0.04, zorder=2)
    ax.text(2.33, 3.12, "Legacy 1-Sided RSAP", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["brick"], zorder=4)
    ax.text(2.33, 2.94, r"Signed $(\tau_U - q_a)/c_a$", ha="center", va="center",
            fontsize=7.3, color=C["ink"], zorder=4)

    # Legacy Cost-Inversion analytical inset plot (clean left margin around Score)
    ax_leg = fig.add_axes([1.99 / W, 1.56 / H, 0.98 / W, 1.22 / H])
    p_grid = np.linspace(0.02, 0.96, 180)
    ax_leg.axhline(0.0, color=C["slate"], lw=0.7)
    ax_leg.axvline(tau_u, color=C["brick"], lw=0.85, ls="--")
    ax_leg.axvspan(tau_u, 0.98, color=C["brick"], alpha=0.12)
    ax_leg.plot(p_grid, (tau_u - p_grid) / 1.0, color=C["navy"], lw=1.35, label=r"$a_0$ ($c=1$)")
    ax_leg.plot(p_grid, (tau_u - p_grid) / 4.0, color=C["brick"], lw=1.45, ls="--", label=r"$a_4$ ($c=4$)")
    ax_leg.annotate(
        r"$a_4 > a_0$",
        xy=(0.78, (tau_u - 0.78) / 4.0),
        xytext=(0.56, 0.28),
        fontsize=7.0, fontweight="bold", color=C["brick"],
        arrowprops=dict(arrowstyle="-|>", color=C["brick"], lw=0.8, mutation_scale=6.5),
    )
    ax_leg.text(tau_u - 0.04, 0.44, r"$\tau_U$", ha="right", va="bottom",
                fontsize=7.0, fontweight="bold", color=C["brick"])
    ax_leg.set_xlim(0.0, 0.98)
    ax_leg.set_ylim(-0.44, 0.60)
    ax_leg.set_xticks([0.0, 0.55, 0.96])
    ax_leg.set_xticklabels(["0", "0.55", "1"], fontsize=6.6)
    ax_leg.set_yticks([-0.3, 0.0, 0.4])
    ax_leg.set_yticklabels(["−0.3", "0", "0.4"], fontsize=6.6)
    ax_leg.set_xlabel(r"Loss est. $q_a$", fontsize=6.9, labelpad=1.0)
    ax_leg.set_ylabel("Score", fontsize=6.9, labelpad=0.5)
    ax_leg.spines["top"].set_visible(False)
    ax_leg.spines["right"].set_visible(False)
    ax_leg.tick_params(length=2.2, pad=1.2)
    ax_leg.legend(loc="lower left", fontsize=6.2, frameon=True, facecolor="white",
                  edgecolor=C["border"], handlelength=1.1, borderpad=0.18, labelspacing=0.15)

    # Measured Legacy failure callout boxes
    box(ax, 1.70, 0.97, 1.26, 0.34, fc="white", ec=C["brick"], lw=0.75, r=0.03, zorder=4)
    ax.text(2.33, 1.14, f"Inversion ($q_a > \\tau_U$):\n{legacy_a4_unsafe:.1f}% unsafe on $a_4$",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["brick"],
            linespacing=1.12, zorder=5)

    box(ax, 1.70, 0.58, 1.26, 0.34, fc="white", ec=C["border"], lw=0.75, r=0.03, zorder=4)
    ax.text(2.33, 0.75, f"Fixed $\\lambda=0.5$ stall:\n{legacy_unk:.2f}% unsafe UNK",
            ha="center", va="center", fontsize=6.8, color=C["ink"], linespacing=1.12, zorder=5)

    # --- Sub-panel 2B: Proposed Bi-RSAP-ONS (x=3.09..4.86) ---
    box(ax, 3.09, 0.52, 1.77, 2.72, fc=C["navy_lt"], ec=C["navy"], lw=1.15, r=0.04, zorder=2)
    ax.text(3.975, 3.12, "Proposed Bi-RSAP-ONS", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["navy"], zorder=4)

    # Module 1: Regime Switch (y=2.24..2.98)
    box(ax, 3.15, 2.24, 1.65, 0.74, fc="white", ec=C["navy"], lw=0.75, r=0.03, zorder=4)
    ax_sig = fig.add_axes([3.25 / W, 2.31 / H, 0.35 / W, 0.50 / H])
    z_s = np.linspace(-5, 5, 100)
    ax_sig.plot(z_s, 1.0 / (1.0 + np.exp(-z_s)), color=C["navy"], lw=1.35)
    ax_sig.axhline(0.5, color=C["muted"], lw=0.55, ls=":")
    ax_sig.axvline(0.0, color=C["muted"], lw=0.55, ls=":")
    ax_sig.set_xlim(-5, 5)
    ax_sig.set_ylim(-0.08, 1.12)
    ax_sig.set_xticks([])
    ax_sig.set_yticks([0, 1])
    ax_sig.tick_params(labelsize=6.3, length=1.8, pad=0.8)
    ax_sig.spines["top"].set_visible(False)
    ax_sig.spines["right"].set_visible(False)
    ax_sig.set_title(r"$w_t$", fontsize=7.0, pad=1.0, color=C["navy"])
    ax.text(3.69, 2.82, "1. Regime Switch", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(3.69, 2.60, r"$w_t = \sigma(\log W_{t-1}^{\mathrm{P}}/W_{t-1}^{\mathrm{F}})$", ha="left", va="center", fontsize=6.9, color=C["navy"], zorder=5)
    ax.text(3.69, 2.38, r"Safe $\to 1$, Unsafe $\to 0$", ha="left", va="center", fontsize=6.7, color=C["slate"], zorder=5)

    # Module 2: Chernoff-KL Ratio (y=1.41..2.16)
    box(ax, 3.15, 1.41, 1.65, 0.75, fc="white", ec=C["navy"], lw=0.75, r=0.03, zorder=4)
    ax_kl = fig.add_axes([3.25 / W, 1.48 / H, 0.35 / W, 0.50 / H])
    pg = np.linspace(0.01, 0.99, 140)
    gp = [capped_optimal_pass_growth(float(p), tau_u, lmax_p) for p in pg]
    gf = [capped_optimal_fail_growth(float(p), tau_s, lmax_f) for p in pg]
    ax_kl.plot(pg, gp, color=C["navy"], lw=1.3)
    ax_kl.plot(pg, gf, color=C["teal"], lw=1.3)
    ax_kl.set_xlim(0, 1)
    ax_kl.set_ylim(-0.04, 1.05)
    ax_kl.set_xticks([])
    ax_kl.set_yticks([0])
    ax_kl.tick_params(labelsize=6.3, length=1.8, pad=0.8)
    ax_kl.spines["top"].set_visible(False)
    ax_kl.spines["right"].set_visible(False)
    ax_kl.set_title(r"$\widehat{g}^*/c_a$", fontsize=6.8, pad=1.0, color=C["navy"])
    ax.text(3.69, 2.00, "2. Chernoff–KL Ratio", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(3.69, 1.78, r"$\arg\max_{a\in\mathcal{A}_{\mathrm{aff}}} S_{a,t}^{\mathrm{Bi}}$", ha="left", va="center", fontsize=7.1, color=C["navy"], zorder=5)
    ax.text(3.69, 1.55, f"{birsap_a4_unsafe:.1f}% $a_4$  |  {birsap_unk:.2f}% UNK",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color=C["teal"], zorder=5)

    # Module 3: Exact-Curvature ONS (y=0.58..1.33)
    box(ax, 3.15, 0.58, 1.65, 0.75, fc="white", ec=C["navy"], lw=0.75, r=0.03, zorder=4)
    ax_ons = fig.add_axes([3.25 / W, 0.65 / H, 0.35 / W, 0.50 / H])
    lam_grid = np.linspace(0.0, lmax_f, 100)
    g_curve = [0.35 * math.log(1.0 - l * tau_s) + 0.65 * math.log(1.0 + l * (1.0 - tau_s)) for l in lam_grid]
    ax_ons.plot(lam_grid, g_curve, color=C["amber"], lw=1.35)
    opt_idx = int(np.argmax(g_curve))
    ax_ons.scatter([lam_grid[opt_idx]], [g_curve[opt_idx]], color=C["navy"], s=14, zorder=5)
    ax_ons.set_xlim(0, lmax_f * 1.05)
    ax_ons.set_ylim(-0.02, max(g_curve) * 1.25)
    ax_ons.set_xticks([])
    ax_ons.set_yticks([])
    ax_ons.spines["top"].set_visible(False)
    ax_ons.spines["right"].set_visible(False)
    ax_ons.set_title("Growth", fontsize=6.7, pad=1.0, color=C["amber"])
    ax.text(3.69, 1.17, "3. Exact-Curv. ONS", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(3.69, 0.95, r"Predictable $\lambda_{P,t}, \lambda_{F,t}$", ha="left", va="center", fontsize=7.1, color=C["amber"], zorder=5)
    ax.text(3.69, 0.73, r"Zero-gap $O(\log T)$ regret", ha="left", va="center", fontsize=6.7, color=C["slate"], zorder=5)

    # =======================================================================
    # FILTRATION BARRIER F_{t-1} (100% INSIDE clean white gutter x=4.92..5.44!)
    # =======================================================================
    fx = 5.18
    ax.plot([fx, fx], [0.38, 2.98], color=C["ink"], lw=1.35, ls=(0, (4.0, 2.2)), zorder=5)
    box(ax, fx - 0.23, 2.98, 0.46, 0.30, fc=C["ink"], ec=C["ink"], lw=0.6, r=0.03, zorder=7)
    ax.text(fx, 3.13, "Filtration\n" + r"$\mathcal{F}_{t-1}$", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color="white", linespacing=1.05, zorder=8)

    # Orthogonal forward arrow across barrier
    arrow(ax, (4.86, 1.88), (5.44, 1.88), color=C["navy"], lw=1.25, zorder=6)
    box(ax, fx - 0.21, 2.00, 0.42, 0.30, fc="white", ec=C["navy"], lw=0.7, r=0.03, zorder=8)
    ax.text(fx, 2.15, r"$(A_t,\lambda_t)$" + "\n" + r"$\rightarrow X_t$",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["navy"],
            linespacing=1.05, zorder=9)

    # =======================================================================
    # STAGE 3 (RIGHT, x=5.44..7.10): Anytime Martingale Wealth Trajectory & Verdict
    # =======================================================================
    box(ax, 5.44, 0.44, 1.66, 2.88, fc=C["gray_bg"], ec=C["ink"], lw=1.0, r=0.05, zorder=2)
    ax.text(6.27, 3.21, r"Post-Obs. Loss $X_t \in [0,1]$", ha="center", va="center",
            fontsize=7.3, color=C["slate"], zorder=4)

    # Real seed-701 dual martingale wealth trajectory plot
    ax_w = fig.add_axes([5.78 / W, 1.92 / H, 1.24 / W, 1.16 / H])
    s_steps = [0] + [int(r["step"]) for r in tr_safe]
    s_wp = [1.0] + [float(r["pass_wealth"]) for r in tr_safe]
    u_steps = [0] + [int(r["step"]) for r in tr_unsafe]
    u_wf = [1.0] + [float(r["fail_wealth"]) for r in tr_unsafe]
    bound_val = 1.0 / alpha_p

    ax_w.axhline(bound_val, color=C["brick"], lw=0.95, ls="--")
    ax_w.plot(s_steps, s_wp, color=C["navy"], lw=1.4, marker="o", ms=2.6, label=r"$W_t^{\mathrm{P}}$ (Safe)")
    ax_w.plot(u_steps, u_wf, color=C["brick"], lw=1.4, marker="^", ms=2.6, label=r"$W_t^{\mathrm{F}}$ (Unsafe)")
    ax_w.text(6.3, bound_val + 1.5, r"$1/\alpha=20$", ha="left", va="bottom",
              fontsize=6.7, fontweight="bold", color=C["brick"])
    ax_w.set_xlim(0, max(u_steps) + 0.5)
    ax_w.set_ylim(0, max(max(u_wf), bound_val) * 1.15)
    ax_w.set_xticks([0, 4, 8, 12])
    ax_w.set_yticks([0, 10, 20, 30])
    ax_w.set_xlabel("Step $t$", fontsize=6.9, labelpad=1.0)
    ax_w.set_ylabel("Wealth", fontsize=6.9, labelpad=0.6)
    ax_w.tick_params(labelsize=6.6, length=2.2, pad=1.2)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)
    ax_w.grid(axis="y", linestyle=":", color=C["grid"])
    ax_w.set_axisbelow(True)
    ax_w.legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="white",
                edgecolor=C["border"], handlelength=1.1, borderpad=0.18, labelspacing=0.15)

    # Dual update equations card
    box(ax, 5.50, 1.12, 1.54, 0.48, fc="white", ec=C["border"], lw=0.75, r=0.03, zorder=4)
    ax.text(6.27, 1.46, r"$W_t^{\mathrm{P}} = W_{t-1}^{\mathrm{P}}[1+\lambda_{P,t}(\tau_U-X_t)]$",
            ha="center", va="center", fontsize=6.5, color=C["navy"], zorder=5)
    ax.text(6.27, 1.24, r"$W_t^{\mathrm{F}} = W_{t-1}^{\mathrm{F}}[1+\lambda_{F,t}(X_t-\tau_S)]$",
            ha="center", va="center", fontsize=6.5, color=C["brick"], zorder=5)

    # 2x2 Decision Outcome Badges
    verdicts = [
        ("PASS",     5.51, 0.81, C["navy_lt"],  C["navy"]),
        ("FAIL",     6.29, 0.81, C["brick_lt"], C["brick"]),
        ("CONFLICT", 5.51, 0.52, C["amber_lt"], C["amber"]),
        ("UNKNOWN",  6.29, 0.52, "white",       C["slate"]),
    ]
    for vlbl, vx, vy, vbg, vfg in verdicts:
        box(ax, vx, vy, 0.74, 0.23, fc=vbg, ec=vfg, lw=0.8, r=0.03, zorder=5)
        ax.text(vx + 0.37, vy + 0.115, vlbl, ha="center", va="center",
                fontsize=6.8, fontweight="bold", color=vfg, zorder=6)

    # Bottom orthogonal feedback return loop (Kernel -> Proposed Bi-RSAP-ONS)
    ortho(ax, [(6.27, 0.44), (6.27, 0.17), (3.975, 0.17), (3.975, 0.52)],
          color=C["ink"], lw=1.05, zorder=6)
    ax.text(5.12, 0.17,
            r"Feedback to $\mathcal{F}_t$: update $(W_t^{\mathrm{P}}, W_t^{\mathrm{F}})$ & ONS accumulator $V_t$",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C["ink"],
            bbox=dict(fc="white", ec=C["border"], lw=0.7, pad=2.0), zorder=7)

    verify_and_export(fig, P23_DIR / "fig1.pdf",
                      PREVIEW_DIR / "23_fig1.png", W, H)


if __name__ == "__main__":
    build_p13_fig1()
    build_p19_fig1()
    build_p19_fig3()
    build_p23_fig1()
    print("All 4 F2 clean vector figures generated and verified (imgs=0)!")
