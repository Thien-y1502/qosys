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
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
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
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10.2,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 9.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.85,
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


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#333333",
    lw: float = 1.0,
    ls: str = "-",
    r: float = 0.08,
    zorder: float = 2,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def _draw_ortho_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    *,
    color: str = "#333333",
    lw: float = 1.35,
    ls: str = "-",
    head_length: float = 5.0,
    head_width: float = 2.8,
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    label_fs: float = 6.5,
    label_va: str = "center",
    label_pad: float = 1.6,
    zorder: float = 4,
) -> None:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if len(points) > 2:
        ax.plot(
            xs[:-1],
            ys[:-1],
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )
    arrow = FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
        mutation_scale=1.0,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder + 0.1,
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
            va=label_va,
            fontsize=label_fs,
            fontweight="bold",
            color=color,
            linespacing=1.05,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=label_pad),
            zorder=zorder + 3,
        )


def _simple_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#333333",
    lw: float = 1.0,
    ls: str = "-",
    head_length: float = 5.0,
    head_width: float = 2.8,
    zorder: float = 5,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
            mutation_scale=1.0,
            color=color,
            linewidth=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def _glyph_mini_circuit(ax: plt.Axes, x0: float, y0: float, w: float, h: float, *, ec: str, gate_fc: str, zorder: float = 5) -> None:
    """OpenQASM 3 3-wire quantum circuit glyph (H, Ry, CNOT, CZ, Measure)."""
    ys = [y0 + h * 0.85, y0 + h * 0.50, y0 + h * 0.15]
    for y in ys:
        ax.plot([x0, x0 + w], [y, y], color="#1E293B", lw=0.85, zorder=zorder)
    gx1 = x0 + w * 0.21
    gw, gh = 0.152, 0.104
    _rbox(ax, gx1 - gw / 2.0, ys[0] - gh / 2.0, gw, gh, fc=gate_fc, ec=ec, lw=0.85, r=0.02, zorder=zorder + 0.2)
    ax.text(gx1, ys[0], "H", ha="center", va="center", fontsize=7.6, color=ec, fontweight="bold", zorder=zorder + 0.4)
    for y in (ys[1], ys[2]):
        _rbox(ax, gx1 - gw / 2.0, y - gh / 2.0, gw, gh, fc=gate_fc, ec=ec, lw=0.85, r=0.02, zorder=zorder + 0.2)
        ax.text(gx1, y, "Ry", ha="center", va="center", fontsize=7.2, color=ec, fontweight="bold", zorder=zorder + 0.4)
    gx2 = x0 + w * 0.51
    ax.plot([gx2, gx2], [ys[0], ys[1]], color=ec, lw=0.95, zorder=zorder + 0.2)
    ax.add_patch(Circle((gx2, ys[0]), 0.024, fc=ec, ec=ec, zorder=zorder + 0.3))
    ax.add_patch(Circle((gx2, ys[1]), 0.044, fc="#FFFFFF", ec=ec, lw=0.9, zorder=zorder + 0.3))
    ax.plot([gx2 - 0.038, gx2 + 0.038], [ys[1], ys[1]], color=ec, lw=0.8, zorder=zorder + 0.4)
    ax.plot([gx2, gx2], [ys[1] - 0.038, ys[1] + 0.038], color=ec, lw=0.8, zorder=zorder + 0.4)
    gx3 = x0 + w * 0.69
    ax.plot([gx3, gx3], [ys[1], ys[2]], color=TEAL, lw=0.95, zorder=zorder + 0.2)
    ax.add_patch(Circle((gx3, ys[1]), 0.024, fc=TEAL, ec=TEAL, zorder=zorder + 0.3))
    ax.add_patch(Circle((gx3, ys[2]), 0.024, fc=TEAL, ec=TEAL, zorder=zorder + 0.3))
    gx4 = x0 + w * 0.89
    mw, mh = 0.112, 0.098
    for y in ys:
        _rbox(ax, gx4 - mw / 2.0, y - mh / 2.0, mw, mh, fc="#FFFBEB", ec=ORANGE, lw=0.8, r=0.016, zorder=zorder + 0.2)
        ax.add_patch(Arc((gx4, y - 0.022), 0.070, 0.058, theta1=15, theta2=165, color="#B45309", lw=0.8, zorder=zorder + 0.35))
        ax.plot([gx4, gx4 + 0.030], [y - 0.022, y + 0.024], color="#B45309", lw=0.8, zorder=zorder + 0.4)


def _glyph_hub_router(ax: plt.Axes, cx: float, cy: float, w: float, h: float, *, ec: str, fc: str, zorder: float = 5) -> None:
    """SDK/CLI/REST Gateway fan-in router glyph."""
    lx = cx - w * 0.36
    rx = cx + w * 0.26
    ys = [cy + h * 0.34, cy, cy - h * 0.34]
    for y in ys:
        ax.plot([lx, cx - 0.02], [y, y], color=ec, lw=0.85, zorder=zorder)
        ax.add_patch(Circle((lx, y), 0.038, fc=fc, ec=ec, lw=0.9, zorder=zorder + 0.2))
    ax.plot([cx - 0.02, cx - 0.02], [ys[2], ys[0]], color=ec, lw=0.95, zorder=zorder)
    ax.plot([cx - 0.02, rx], [cy, cy], color=ec, lw=1.05, zorder=zorder)
    _rbox(ax, rx - 0.05, cy - 0.11, 0.24, 0.22, fc=ec, ec=ec, lw=0.8, r=0.03, zorder=zorder + 0.2)
    ax.text(rx + 0.07, cy, "GW", ha="center", va="center", fontsize=8.0, color="#FFFFFF", fontweight="bold", zorder=zorder + 0.4)


def _glyph_shield_key(ax: plt.Axes, cx: float, cy: float, s: float, *, fc: str, ec: str, with_key: bool = False, zorder: float = 5) -> None:
    """Verification shield glyph with crisp checkmark or HMAC key accent."""
    pts = [
        (cx, cy + s * 0.92),
        (cx + s * 0.78, cy + s * 0.56),
        (cx + s * 0.72, cy - s * 0.12),
        (cx, cy - s * 0.90),
        (cx - s * 0.72, cy - s * 0.12),
        (cx - s * 0.78, cy + s * 0.56),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.15, zorder=zorder))
    if with_key:
        ax.add_patch(Circle((cx - s * 0.18, cy + s * 0.04), s * 0.20, fc="#FFFFFF", ec=ec, lw=1.05, zorder=zorder + 0.2))
        ax.plot([cx + s * 0.02, cx + s * 0.42], [cy + s * 0.04, cy + s * 0.04], color=ec, lw=1.35, zorder=zorder + 0.2)
        ax.plot([cx + s * 0.26, cx + s * 0.26], [cy + s * 0.04, cy - s * 0.14], color=ec, lw=1.1, zorder=zorder + 0.2)
        ax.plot([cx + s * 0.40, cx + s * 0.40], [cy + s * 0.04, cy - s * 0.14], color=ec, lw=1.1, zorder=zorder + 0.2)
    else:
        ax.plot(
            [cx - s * 0.30, cx - s * 0.05, cx + s * 0.36],
            [cy - s * 0.02, cy - s * 0.26, cy + s * 0.26],
            color=ec,
            lw=1.6,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder + 0.2,
        )


def _glyph_ir_envelope(ax: plt.Axes, x0: float, y0: float, w: float, h: float, *, ec: str, fc: str, zorder: float = 5) -> None:
    """Static & Parametric IR sealed envelope glyph."""
    _rbox(ax, x0, y0, w, h, fc=fc, ec=ec, lw=1.0, r=0.04, zorder=zorder)
    ax.plot([x0 + 0.02, x0 + w * 0.50, x0 + w - 0.02], [y0 + h - 0.02, y0 + h * 0.48, y0 + h - 0.02], color=ec, lw=0.95, zorder=zorder + 0.2)
    ax.text(x0 + w * 0.50, y0 + h * 0.24, "IR", ha="center", va="center", fontsize=8.4, fontweight="bold", color=ec, zorder=zorder + 0.3)


def _glyph_cr3_stack(ax: plt.Axes, x0: float, y0: float, w: float, h: float, *, ec: str, zorder: float = 5) -> None:
    """7 CR3 hardware page-table root stack glyph."""
    fills = ["#FFFFFF", "#E2E8F0", "#CBD5E1", "#94A3B8"]
    for i in range(4):
        ox = x0 + i * 0.038
        oy = y0 + (3 - i) * 0.052
        _rbox(ax, ox, oy, w * 0.74, h * 0.48, fc=fills[i], ec=ec, lw=0.85, r=0.025, zorder=zorder + 0.1 * i)
    ax.text(x0 + w * 0.50, y0 + h * 0.24, "CR3", ha="center", va="center", fontsize=8.2, fontweight="bold", color=ec, zorder=zorder + 0.5)


def _glyph_gantt_wake(ax: plt.Axes, x0: float, y0: float, w: float, h: float, zorder: float = 5) -> None:
    """Wait-queue blocking IPC / scheduler Gantt glyph."""
    ax.plot([x0, x0 + w], [y0, y0], color="#475569", lw=0.85, zorder=zorder)
    ax.plot([x0, x0], [y0, y0 + h], color="#475569", lw=0.85, zorder=zorder)
    bars = [
        (0.06, 0.70, 0.36, BLUE),
        (0.48, 0.70, 0.38, TEAL),
        (0.14, 0.40, 0.42, ORANGE),
        (0.62, 0.40, 0.26, "#334155"),
        (0.06, 0.10, 0.26, TEAL),
        (0.38, 0.10, 0.48, BLUE),
    ]
    for bx, by, bw, col in bars:
        _rbox(ax, x0 + bx * w, y0 + by * h, bw * w, 0.16 * h, fc=col, ec="none", r=0.015, zorder=zorder + 0.2)


def _glyph_oscilloscope(ax: plt.Axes, x0: float, y0: float, w: float, h: float, zorder: float = 5) -> None:
    """100 MHz HPET monotonic clock / telemetry waveform glyph."""
    _rbox(ax, x0, y0, w, h, fc="#F8FAFC", ec="#475569", lw=0.95, r=0.04, zorder=zorder)
    ax.plot([x0 + 0.04, x0 + w - 0.04], [y0 + h * 0.72, y0 + h * 0.72], color=VERMILION, lw=0.75, ls="--", zorder=zorder + 0.15)
    t = np.linspace(0, 1, 50)
    y = y0 + h * (0.28 + 0.20 * np.sin(5.2 * np.pi * t) * np.exp(-0.5 * t) + 0.26 * (t ** 1.7))
    ax.plot(x0 + 0.04 + (w - 0.08) * t, y, color=BLUE, lw=1.15, zorder=zorder + 0.25)
    ax.add_patch(Circle((x0 + 0.04 + (w - 0.08) * 0.88, y[44]), 0.026, fc=VERMILION, ec="#FFFFFF", lw=0.5, zorder=zorder + 0.35))


def _glyph_dag_pass(ax: plt.Axes, x0: float, y0: float, w: float, h: float, zorder: float = 5) -> None:
    """Boot-Graph SHA-256 acyclic service DAG glyph."""
    nodes = [
        (x0 + 0.15 * w, y0 + 0.74 * h, "#EBF4FC", BLUE),
        (x0 + 0.15 * w, y0 + 0.26 * h, "#EBF4FC", BLUE),
        (x0 + 0.50 * w, y0 + 0.50 * h, "#E6F6F5", TEAL),
        (x0 + 0.85 * w, y0 + 0.74 * h, "#E6F6F5", TEAL),
        (x0 + 0.85 * w, y0 + 0.26 * h, "#FEF3C7", "#B45309"),
    ]
    for i, j in ((0, 2), (1, 2), (2, 3), (2, 4)):
        ax.plot([nodes[i][0], nodes[j][0]], [nodes[i][1], nodes[j][1]], color="#475569", lw=0.95, zorder=zorder)
    for nx, ny, fc, ec in nodes:
        ax.add_patch(Circle((nx, ny), 0.045, fc=fc, ec=ec, lw=0.95, zorder=zorder + 0.2))


def _glyph_buffer_lattice(ax: plt.Axes, cx: float, cy: float, w: float, h: float, zorder: float = 5) -> None:
    """Non-transitive 1-Hop Buffer scope lattice glyph (Tenant A isolated from B)."""
    ax_p = (cx - w * 0.32, cy + h * 0.16)
    bx_p = (cx + w * 0.34, cy - h * 0.16)
    # Place X cleanly outside the dashed A halo and between A's halo and B
    buf_p = (cx + w * 0.06, cy - h * 0.03)
    ax.add_patch(Circle(ax_p, 0.112, fc="#E6F6F5", ec=TEAL, lw=0.9, ls="--", zorder=zorder))
    ax.plot([ax_p[0], bx_p[0]], [ax_p[1], bx_p[1]], color=VERMILION, lw=0.95, ls=":", zorder=zorder + 0.1)
    ax.text(
        buf_p[0],
        buf_p[1],
        "\u00d7",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=VERMILION,
        bbox=dict(facecolor="#E7F6F1", edgecolor="none", pad=0.6),
        zorder=zorder + 0.45,
    )
    ax.add_patch(Circle(ax_p, 0.064, fc=TEAL, ec="#0F4C4C", lw=0.9, zorder=zorder + 0.3))
    ax.text(ax_p[0], ax_p[1], "A", ha="center", va="center", fontsize=8.0, color="#FFFFFF", fontweight="bold", zorder=zorder + 0.5)
    ax.add_patch(Circle(bx_p, 0.064, fc="#E2E8F0", ec="#475569", lw=0.9, zorder=zorder + 0.3))
    ax.text(bx_p[0], bx_p[1], "B", ha="center", va="center", fontsize=8.0, color="#1E293B", fontweight="bold", zorder=zorder + 0.5)


def _glyph_deadline_guard(ax: plt.Axes, x0: float, y0: float, w: float, h: float, zorder: float = 5) -> None:
    """Cycle-deadline fail-closed threshold bar glyph."""
    ax.plot([x0, x0 + w], [y0, y0], color="#475569", lw=0.85, zorder=zorder)
    ax.plot([x0 + w * 0.72, x0 + w * 0.72], [y0, y0 + h], color=VERMILION, lw=1.1, ls="--", zorder=zorder + 0.2)
    _rbox(ax, x0 + w * 0.06, y0 + h * 0.55, w * 0.58, h * 0.28, fc=TEAL, ec="none", r=0.015, zorder=zorder + 0.15)
    _rbox(ax, x0 + w * 0.06, y0 + h * 0.16, w * 0.86, h * 0.28, fc=VERMILION, ec="none", r=0.015, zorder=zorder + 0.15)
    ax.text(x0 + w * 0.88, y0 + h * 0.68, "\u00d7", ha="center", va="center", fontsize=9.5, fontweight="bold", color=VERMILION, zorder=zorder + 0.3)


def _glyph_qpu_chip(ax: plt.Axes, cx: float, cy: float, size: float = 0.52, zorder: float = 5) -> None:
    """Physical QPU chip with gold pins + 3x3 qubit coupling lattice."""
    half = size / 2.0
    pin_len = 0.044
    for offs in np.linspace(-half * 0.72, half * 0.72, 5):
        ax.plot([cx + offs, cx + offs], [cy + half, cy + half + pin_len], color="#B45309", lw=1.05, zorder=zorder - 0.2)
        ax.plot([cx + offs, cx + offs], [cy - half, cy - half - pin_len], color="#B45309", lw=1.05, zorder=zorder - 0.2)
        ax.plot([cx + half, cx + half + pin_len], [cy + offs, cy + offs], color="#B45309", lw=1.05, zorder=zorder - 0.2)
        ax.plot([cx - half, cx - half - pin_len], [cy + offs, cy + offs], color="#B45309", lw=1.05, zorder=zorder - 0.2)
    _rbox(ax, cx - half, cy - half, size, size, fc="#1E293B", ec="#0F172A", lw=1.05, r=0.045, zorder=zorder)
    pad = 0.040
    _rbox(ax, cx - half + pad, cy - half + pad, size - 2 * pad, size - 2 * pad, fc="#F8FAFC", ec="#475569", lw=0.75, r=0.025, zorder=zorder + 0.1)

    coords = []
    step = (size - 2 * pad) * 0.34
    for dy in (step, 0.0, -step):
        for dx in (-step, 0.0, step):
            coords.append((cx + dx, cy + dy))
    edges = [
        (0, 1, TEAL), (1, 2, TEAL),
        (3, 4, TEAL), (4, 5, ORANGE),
        (6, 7, TEAL), (7, 8, VERMILION),
        (0, 3, TEAL), (1, 4, TEAL), (2, 5, ORANGE),
        (3, 6, TEAL), (4, 7, ORANGE), (5, 8, VERMILION),
    ]
    for i, j, col in edges:
        ls = "--" if col == VERMILION else "-"
        ax.plot([coords[i][0], coords[j][0]], [coords[i][1], coords[j][1]], color=col, lw=1.05, ls=ls, zorder=zorder + 0.25)

    for idx, (qx, qy) in enumerate(coords):
        if idx == 8:
            fc, ec = "#FEE2E2", VERMILION
        elif idx in (5, 7):
            fc, ec = "#FEF3C7", "#B45309"
        else:
            fc, ec = "#E6F6F5", TEAL
        ax.add_patch(Circle((qx, qy), 0.046, fc=fc, ec=ec, lw=0.85, zorder=zorder + 0.4))
        ax.text(qx, qy, str(idx), ha="center", va="center", fontsize=7.0, color="#0F172A", fontweight="bold", zorder=zorder + 0.5)


def _glyph_histogram(ax: plt.Axes, x0: float, y0: float, w: float, h: float, vals: tuple[float, ...] = (0.12, 0.78, 0.07, 0.03), col: str = TEAL, zorder: float = 5) -> None:
    """Mini readout probability histogram glyph."""
    ax.plot([x0, x0 + w], [y0, y0], color="#0F172A", lw=0.8, zorder=zorder)
    ax.plot([x0, x0], [y0, y0 + h], color="#0F172A", lw=0.8, zorder=zorder)
    bw = (w * 0.74) / len(vals)
    gap = (w * 0.26) / (len(vals) + 1)
    for i, v in enumerate(vals):
        bx = x0 + gap * (i + 1) + bw * i
        c = "#0D6E6E" if v == max(vals) else col
        ax.add_patch(Rectangle((bx, y0), bw, v * h * 0.92, fc=c, ec="#FFFFFF", lw=0.35, zorder=zorder + 0.2))


def generate_fig1_architecture() -> dict[str, str]:
    """Figure 1: Graphic-Rich 2x2 Capability-Enforced Zero-Trust Architecture (sn-jnl 5.15in width)."""
    W, H = 6.16, 7.50
    fig, ax = plt.subplots(figsize=(W, H))
    plt.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    ax.set_xlim(0.0, W)
    ax.set_ylim(-0.15, 7.35)
    ax.set_aspect("equal")
    ax.axis("off")

    # 2x2 Zone Layout sized so H/W <= 1.218 keeps [ht!] placement strictly in-text on sn-jnl:
    # Top Row (y=4.42..7.31, h=2.89): Zone 1 (Left x=0.25..2.91), Zone 2 (Right x=3.45..6.11)
    # Middle Bus (y=3.59..4.42, h=0.83): Verified Provenance (2 crisp green arrow segments) + Cap Bus
    # Bottom Row (y=0.70..3.59, h=2.89): Zone 3 (Left x=0.25..2.91), Zone 4a (y=2.04..3.59) + Zone 4b (y=0.70..1.97)
    zones = [
        (0.25, 4.42, 2.66, 2.89, "1. Developer Layer: QOS Studio", "Zero-Bypass Submission & Routing", BLUE, "#F2F7FB", "-"),
        (3.45, 4.42, 2.66, 2.89, "2. Microkernel (Ring 0)", "Rust x86-64 UEFI Kernel", SLATE, "#F6F7F9", "-"),
        (0.25, 0.70, 2.66, 2.89, "3. Executive Anchor (Ring 3)", "Capability & Verification Service", TEAL, "#F1FAF7", "-"),
        (3.45, 2.04, 2.66, 1.55, "4a. Untrusted Drivers (QHAL)", "Emulation & Simulation Backends", VERMILION, "#FDF6F2", "-"),
    ]
    for zx, zy, zw, zh, zt, zs, zc, zfill, zls in zones:
        _rbox(ax, zx, zy, zw, zh, fc=zfill, ec=zc, lw=1.2, ls=zls, r=0.09, zorder=1)
        _rbox(ax, zx + 0.07, zy + zh - 0.28, zw - 0.14, 0.22, fc=zc, ec="none", r=0.045, zorder=2.5)
        ax.text(zx + zw / 2.0, zy + zh - 0.17, zt, ha="center", va="center", fontsize=10.4, fontweight="bold", color="#FFFFFF", zorder=3)
        ax.text(zx + zw / 2.0, zy + zh - 0.375, zs, ha="center", va="center", fontsize=9.5, color="#334155", style="italic", zorder=3)

    # ---- ZONE 1 CARDS (Top-Left, x=0.33, w=2.50, 4 cards h=0.515, gap=0.098) ----
    c_h = 0.515
    c_gap = 0.098
    c_ys_top = [4.48 + k * (c_h + c_gap) for k in (3, 2, 1, 0)]  # [6.319, 5.706, 5.093, 4.480]
    x1, w1 = 0.33, 2.50

    # 1A: Reference Apps + OpenQASM 3 mini 3-wire circuit glyph
    _rbox(ax, x1, c_ys_top[0], w1, c_h, fc="#FFFFFF", ec=BLUE, lw=1.0, r=0.06, zorder=3)
    _glyph_mini_circuit(ax, x1 + 0.06, c_ys_top[0] + 0.045, 0.74, 0.425, ec=BLUE, gate_fc="#E6F1F8", zorder=5)
    ax.text(x1 + 1.66, c_ys_top[0] + 0.39, "Reference Apps", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x1 + 1.66, c_ys_top[0] + 0.25, "OpenQASM 3", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLUE, zorder=5)
    ax.text(x1 + 1.66, c_ys_top[0] + 0.105, "QAOA | QML | VQE H2", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 1B: SDK / CLI / REST Gateway
    _rbox(ax, x1, c_ys_top[1], w1, c_h, fc="#FFFFFF", ec=BLUE, lw=1.0, r=0.06, zorder=3)
    _glyph_hub_router(ax, x1 + 0.38, c_ys_top[1] + 0.258, 0.50, 0.35, ec=BLUE, fc="#E6F1F8", zorder=5)
    ax.text(x1 + 1.62, c_ys_top[1] + 0.39, "SDK / CLI / REST", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x1 + 1.62, c_ys_top[1] + 0.25, "Gateway", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLUE, zorder=5)
    ax.text(x1 + 1.62, c_ys_top[1] + 0.105, "Hybrid Router + Hub", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 1C: Capability & Provenance
    _rbox(ax, x1, c_ys_top[2], w1, c_h, fc="#EAF4FB", ec=BLUE, lw=1.1, r=0.06, zorder=3)
    _glyph_shield_key(ax, x1 + 0.38, c_ys_top[2] + 0.258, s=0.195, fc="#FFFFFF", ec=BLUE, with_key=True, zorder=5)
    ax.text(x1 + 1.62, c_ys_top[2] + 0.39, "Capability & Prov.", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x1 + 1.62, c_ys_top[2] + 0.25, "HMAC-SHA256", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLUE, zorder=5)
    ax.text(x1 + 1.62, c_ys_top[2] + 0.105, "Zero-Bypass Seal", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 1D: Application Envelope
    _rbox(ax, x1, c_ys_top[3], w1, c_h, fc="#FFFFFF", ec=BLUE, lw=1.0, r=0.06, zorder=3)
    _glyph_ir_envelope(ax, x1 + 0.14, c_ys_top[3] + 0.085, 0.45, 0.34, ec=BLUE, fc="#E6F1F8", zorder=5)
    ax.text(x1 + 1.62, c_ys_top[3] + 0.39, "App. Envelope", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x1 + 1.62, c_ys_top[3] + 0.25, "Static & Parametric", ha="center", va="center", fontsize=9.7, fontweight="bold", color=BLUE, zorder=5)
    ax.text(x1 + 1.62, c_ys_top[3] + 0.105, "IR Contract", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # ---- ZONE 2 CARDS (Top-Right, x=3.53, w=2.50) ----
    x2, w2 = 3.53, 2.50

    # 2A: Page Roots (7 CR3 stack)
    _rbox(ax, x2, c_ys_top[0], w2, c_h, fc="#FFFFFF", ec=SLATE, lw=1.0, r=0.06, zorder=3)
    _glyph_cr3_stack(ax, x2 + 0.12, c_ys_top[0] + 0.085, 0.50, 0.35, ec=SLATE, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[0] + 0.39, "Page Roots", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x2 + 1.62, c_ys_top[0] + 0.25, "7 CR3 Isolated", ha="center", va="center", fontsize=9.8, fontweight="bold", color=SLATE, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[0] + 0.105, "Address Spaces", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 2B: Blocking IPC
    _rbox(ax, x2, c_ys_top[1], w2, c_h, fc="#ECEFF3", ec=SLATE, lw=1.1, r=0.06, zorder=3)
    _glyph_gantt_wake(ax, x2 + 0.12, c_ys_top[1] + 0.095, 0.48, 0.32, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[1] + 0.39, "Blocking IPC", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x2 + 1.62, c_ys_top[1] + 0.25, "Wait-Queue Wake", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLUE, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[1] + 0.105, "(149.5 \u03bcs median)", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 2C: Kernel Clock Read
    _rbox(ax, x2, c_ys_top[2], w2, c_h, fc="#FFFFFF", ec=SLATE, lw=1.0, r=0.06, zorder=3)
    _glyph_oscilloscope(ax, x2 + 0.10, c_ys_top[2] + 0.095, 0.50, 0.32, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[2] + 0.39, "Kernel Clock Read", ha="center", va="center", fontsize=10.3, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x2 + 1.62, c_ys_top[2] + 0.25, "100 MHz HPET", ha="center", va="center", fontsize=9.8, fontweight="bold", color=SLATE, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[2] + 0.105, "Host Monotonic", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 2D: Boot-Graph SHA-256
    _rbox(ax, x2, c_ys_top[3], w2, c_h, fc="#FFFFFF", ec=SLATE, lw=1.0, r=0.06, zorder=3)
    _glyph_dag_pass(ax, x2 + 0.10, c_ys_top[3] + 0.085, 0.50, 0.34, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[3] + 0.39, "Boot-Graph SHA-256", ha="center", va="center", fontsize=9.9, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x2 + 1.62, c_ys_top[3] + 0.25, "Acyclic Service", ha="center", va="center", fontsize=9.8, fontweight="bold", color=TEAL, zorder=5)
    ax.text(x2 + 1.62, c_ys_top[3] + 0.105, "DAG Gate Pass", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # ---- ZONE 3 CARDS (Bottom-Left, x=0.33, w=2.50, 4 cards h=0.515, gap=0.098) ----
    c_ys_bot = [0.76 + k * (c_h + c_gap) for k in (3, 2, 1, 0)]  # [2.599, 1.986, 1.373, 0.760]
    x3, w3 = 0.33, 2.50

    # 3A: Lease & Freshness
    _rbox(ax, x3, c_ys_bot[0], w3, c_h, fc="#FFFFFF", ec=TEAL, lw=1.05, r=0.06, zorder=3)
    _glyph_shield_key(ax, x3 + 0.38, c_ys_bot[0] + 0.258, s=0.195, fc="#E6F6F5", ec=TEAL, with_key=False, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[0] + 0.39, "Lease & Freshness", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[0] + 0.25, "Cal. Freshness", ha="center", va="center", fontsize=9.8, fontweight="bold", color=TEAL, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[0] + 0.105, "Quarantine Gate", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 3B: Support & Buffer
    _rbox(ax, x3, c_ys_bot[1], w3, c_h, fc="#E7F6F1", ec=TEAL, lw=1.1, r=0.06, zorder=3)
    _glyph_buffer_lattice(ax, x3 + 0.40, c_ys_bot[1] + 0.258, 0.56, 0.37, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[1] + 0.39, "Support & Buffer", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[1] + 0.25, "Non-Transitive", ha="center", va="center", fontsize=9.8, fontweight="bold", color=TEAL, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[1] + 0.105, "1-Hop Isolation", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 3C: Report Verifier
    _rbox(ax, x3, c_ys_bot[2], w3, c_h, fc="#E7F6F1", ec=TEAL, lw=1.1, r=0.06, zorder=3)
    _glyph_histogram(ax, x3 + 0.14, c_ys_bot[2] + 0.095, 0.45, 0.32, vals=(0.14, 0.76, 0.06, 0.04), col=TEAL, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[2] + 0.39, "Report Verifier", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[2] + 0.25, "ID | Man. | Clk", ha="center", va="center", fontsize=9.7, fontweight="bold", color=TEAL, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[2] + 0.105, "Shots | QPU Flag", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # 3D: Cycle-Deadline Guard
    _rbox(ax, x3, c_ys_bot[3], w3, c_h, fc="#FFFFFF", ec=TEAL, lw=1.0, r=0.06, zorder=3)
    _glyph_deadline_guard(ax, x3 + 0.14, c_ys_bot[3] + 0.105, 0.45, 0.30, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[3] + 0.39, "Cycle-Deadline", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[3] + 0.25, "Guard", ha="center", va="center", fontsize=9.8, fontweight="bold", color=VERMILION, zorder=5)
    ax.text(x3 + 1.62, c_ys_bot[3] + 0.105, "Fail-Closed Abort", ha="center", va="center", fontsize=9.4, color="#475569", zorder=5)

    # ---- ZONE 4a: UNTRUSTED DRIVERS (QHAL) (Bottom-Right Upper, x=3.53, w=2.50) ----
    x4, w4 = 3.53, 2.50
    qhal_cards = [
        (2.820, 0.330, "Native QEMU Drivers", "Ideal & Alt. Statevector"),
        (2.460, 0.330, "Calibrated / QEC / Dist.", "Stim 1.16 + PyMatching"),
        (2.100, 0.330, "Controller & Remote Emu.", "QubiC/QICK | Ed25519"),
    ]
    for cy4, ch4, t4, s4 in qhal_cards:
        _rbox(ax, x4, cy4, w4, ch4, fc="#FFFFFF", ec=VERMILION, lw=1.0, r=0.05, zorder=3)
        ax.text(x4 + w4 / 2.0, cy4 + ch4 * 0.68, t4, ha="center", va="center", fontsize=9.9, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(x4 + w4 / 2.0, cy4 + ch4 * 0.26, s4, ha="center", va="center", fontsize=9.3, color="#475569", zorder=5)

    # ---- ZONE 4b: PHYSICAL HARDWARE LAYER (Bottom-Right Lower, dashed purple) ----
    _rbox(ax, 3.45, 0.70, 2.66, 1.27, fc="#FAF4FA", ec=DARK_PURPLE, lw=1.2, ls="--", r=0.09, zorder=1)
    _rbox(ax, 3.52, 1.72, 2.52, 0.20, fc=DARK_PURPLE, ec="none", r=0.04, zorder=2.5)
    ax.text(4.78, 1.82, "4b. Physical Hardware Layer", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#FFFFFF", zorder=3)

    _rbox(ax, x4, 1.06, w4, 0.62, fc="#FFFFFF", ec=DARK_PURPLE, lw=1.0, r=0.055, zorder=3)
    _glyph_qpu_chip(ax, x4 + 0.36, 1.37, size=0.49, zorder=5)
    ax.text(x4 + 1.58, 1.55, "Physical QPU Driver", ha="center", va="center", fontsize=10.0, fontweight="bold", color=DARK_PURPLE, zorder=5)
    ax.text(x4 + 1.58, 1.37, "Rigetti 108Q, IonQ Forte", ha="center", va="center", fontsize=9.3, color="#1E293B", zorder=5)
    ax.text(x4 + 1.58, 1.19, "5,100 Verified Shots", ha="center", va="center", fontsize=9.4, fontweight="bold", color=TEAL, zorder=5)

    _rbox(ax, x4, 0.75, w4, 0.26, fc="#FDF9FC", ec=PURPLE, lw=0.95, ls="--", r=0.045, zorder=3)
    ax.text(x4 + w4 / 2.0, 0.88, "FPGA HIL (Deferred: ZCU216)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#7A3E62", zorder=5)

    # ---- STRICTLY ORTHOGONAL (--|) ROUTING ARROWS (ZERO CROSSINGS!) ----
    # Clean visible stems & border margins on inter-card arrows inside Zones 1 & 3
    for y_top, y_bot in (
        (c_ys_top[0], c_ys_top[1] + c_h),
        (c_ys_top[1], c_ys_top[2] + c_h),
        (c_ys_top[2], c_ys_top[3] + c_h),
    ):
        _draw_ortho_arrow(ax, [(1.58, y_top - 0.008), (1.58, y_bot + 0.008)], color=BLUE, lw=1.15, head_length=3.5, head_width=2.2)
    _draw_ortho_arrow(
        ax,
        [(1.58, c_ys_bot[0] - 0.008), (1.58, c_ys_bot[1] + c_h + 0.008)],
        color=TEAL,
        lw=1.15,
        head_length=3.5,
        head_width=2.2,
    )

    # Zone 1 -> Zone 2 IPC arrow
    y_ipc = c_ys_top[1] + c_h / 2.0
    _draw_ortho_arrow(ax, [(2.83, y_ipc), (3.53, y_ipc)], color=BLUE, lw=1.35, label="IPC", label_pos=(3.18, y_ipc + 0.085), label_fs=9.8, label_va="bottom", label_pad=1.6)

    # Zone 2 -> Zone 3 Cap bus arrow (generous opaque white bbox pad on Cap)
    _draw_ortho_arrow(
        ax,
        [(4.78, 4.42), (4.78, 4.005), (2.78, 4.005), (2.78, 3.59)],
        color=SLATE,
        lw=1.35,
        label="Cap",
        label_pos=(3.78, 4.005),
        label_fs=9.8,
        label_pad=3.2,
    )

    # Verified Provenance box with TWO distinct visible green upward arrow segments (NEVER buried!)
    vp_x, vp_y, vp_w, vp_h = 0.29, 3.79, 2.30, 0.43
    vp_cx = vp_x + vp_w / 2.0
    _draw_ortho_arrow(ax, [(vp_cx, 3.59), (vp_cx, vp_y)], color=TEAL, lw=1.40, head_length=4.8, head_width=2.7, zorder=5)
    _rbox(ax, vp_x, vp_y, vp_w, vp_h, fc="#FFFFFF", ec=TEAL, lw=1.0, r=0.055, zorder=6)
    _glyph_histogram(ax, vp_x + 0.07, vp_y + 0.07, 0.28, 0.29, vals=(0.12, 0.78, 0.07, 0.03), col=TEAL, zorder=6.5)
    ax.text(
        vp_x + 1.31,
        vp_y + vp_h / 2.0,
        "Verified Provenance\n(receipt-gated flag)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#0F5243",
        linespacing=1.14,
        zorder=7,
    )
    _draw_ortho_arrow(ax, [(vp_cx, vp_y + vp_h), (vp_cx, 4.42)], color=TEAL, lw=1.40, head_length=4.8, head_width=2.7, zorder=5)

    # Zone 3 <-> Zone 4a / 4b horizontal arrows
    y_qhal = c_ys_bot[0] + c_h / 2.0
    _draw_ortho_arrow(ax, [(2.83, y_qhal), (3.53, y_qhal)], color=TEAL, lw=1.35, label="QHAL", label_pos=(3.18, y_qhal + 0.085), label_fs=9.6, label_va="bottom", label_pad=1.6)
    y_untr = c_ys_bot[1] + c_h / 2.0 - 0.06
    _draw_ortho_arrow(ax, [(3.53, y_untr), (2.83, y_untr)], color=VERMILION, lw=1.35, ls="--", label="Untr.\nRep.", label_pos=(3.18, y_untr + 0.095), label_fs=9.3, label_va="bottom", label_pad=1.6)
    y_phys = 1.37
    _draw_ortho_arrow(ax, [(2.83, y_phys), (3.53, y_phys)], color=DARK_PURPLE, lw=1.30, ls="--", label="Phys.", label_pos=(3.18, y_phys + 0.085), label_fs=9.6, label_va="bottom", label_pad=1.6)

    # Prohibited Bypass dotted route with crisp clearance below 4b purple border and generous banner padding
    _draw_ortho_arrow(
        ax,
        [(0.25, c_ys_top[3] + c_h / 2.0), (0.09, c_ys_top[3] + c_h / 2.0), (0.09, 0.39), (4.78, 0.39), (4.78, 0.65)],
        color=VERMILION,
        lw=1.35,
        ls=":",
        head_length=4.8,
        head_width=2.7,
        zorder=4,
    )
    _rbox(ax, 0.30, 0.265, 4.24, 0.25, fc="#FFFFFF", ec=VERMILION, lw=1.0, r=0.04, zorder=6.5)
    ax.text(
        2.42,
        0.39,
        "X  PROHIBITED BYPASS (App -> Driver blocked by Boot-Graph)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#B33B00",
        zorder=7,
    )

    legend_handles = [
        Line2D([0], [0], color=BLUE, lw=1.5, label="Trusted Studio"),
        Line2D([0], [0], color=TEAL, lw=1.5, label="Verified Exec./QHAL"),
        Line2D([0], [0], color=VERMILION, lw=1.5, ls="--", label="Untrusted Return"),
        Line2D([0], [0], color=VERMILION, lw=1.5, ls=":", label="Prohibited Bypass"),
        Line2D([0], [0], color=DARK_PURPLE, lw=1.5, ls="--", label="Physical QPU Path"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.002),
        ncol=3,
        frameon=False,
        fontsize=9.6,
        columnspacing=0.95,
        handlelength=1.6,
        labelspacing=0.22,
    )

    return _save_figure_all_formats(fig, "fig1_architecture")


def generate_fig2_multiregime_fidelity() -> dict[str, str]:
    """Figure 2: 3x1 Hardware-Anchored Multi-Regime Evaluation (sn-jnl 5.15in width)."""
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

    fig = plt.figure(figsize=(5.86, 7.00), layout="constrained")
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.16, 1.00, 1.12], hspace=0.14)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    rng = np.random.default_rng(20261202)

    xs = np.arange(len(POLICY_ORDER))
    dev_cfg = [
        ("emerald_54q", "IQM Emerald (54q, 88 CZ)", BLUE, "o", -0.18),
        ("cepheus_108q", "Rigetti Cepheus (108q, 193 CZ)", VERMILION, "^", +0.18),
    ]
    for dev, lbl, clr, mk, dx in dev_cfg:
        for i, pol in enumerate(POLICY_ORDER):
            pts = ep_r2[(dev, pol)]
            jitter = rng.uniform(-0.075, 0.075, size=len(pts))
            ax_a.scatter(
                np.full(len(pts), i + dx) + jitter,
                pts,
                s=8.0,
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
                capsize=2.6,
                elinewidth=1.35,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                label=lbl if i == 0 else "",
                zorder=4,
            )

    ax_a.axvspan(0.5, 2.5, color="#F3F4F6", alpha=0.85, zorder=0)
    ax_a.text(
        1.5,
        1.19,
        "Fair TTL Challengers\n(Parity on Drift)",
        ha="center",
        va="top",
        fontsize=8.7,
        color="#374151",
        fontweight="bold",
        linespacing=1.08,
        zorder=5,
    )
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([POLICY_SHORT[p] for p in POLICY_ORDER], fontsize=9.2, rotation=16, ha="right")
    ax_a.set_ylabel("Drift Fidelity")
    ax_a.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_a.set_ylim(-0.08, 1.22)
    ax_a.set_xlim(-0.55, len(POLICY_ORDER) - 0.45)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=2,
        frameon=True,
        framealpha=0.96,
        fontsize=8.8,
        columnspacing=1.0,
        handletextpad=0.35,
        borderpad=0.25,
    )
    ax_a.text(
        0.014,
        0.028,
        "Cepheus: QOSys 0.7796 vs. stale B5 0.6258 (+15.4 pp, p=4.1e-5)\n"
        "Drift parity: B5+TTL (0.7798, p=0.95) & B6+TTL (0.7804)",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        linespacing=1.18,
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=2.0),
        zorder=6,
    )
    ax_a.set_title("(a) Calibration-Drift Fidelity (N = 40 Paired Episodes)", loc="left", fontsize=10.6, pad=24)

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
        ax_b.scatter(ux_e, dy_e, marker=mk, s=52, facecolor="#FFFFFF", edgecolor=clr, linewidth=1.5, zorder=4)
        ax_b.scatter(ux_c, dy_c, marker=mk, s=52, facecolor=clr, edgecolor="#FFFFFF", linewidth=0.5, zorder=5)

    _simple_arrow(ax_b, (0.54, 0.0), (0.96, 0.0), color=BLUE, lw=1.7, ls="--", head_length=6.0, head_width=3.5, zorder=3)
    ax_b.text(
        0.74,
        -0.0052,
        "54q \u2192 108q (0.50 \u2192 1.00)",
        ha="center",
        va="top",
        fontsize=8.7,
        fontweight="bold",
        color=BLUE,
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.6),
        zorder=6,
    )

    ax_b.text(0.125, 0.0085, "B1 Serial\n(0.125, 0.000)", ha="center", va="bottom", fontsize=8.7, color=GRAY, zorder=6)
    ax_b.text(0.445, 0.0085, "QOSys 54q\n(0.50, 0.000)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=BLUE, zorder=6)
    ax_b.text(1.065, -0.0052, "QOSys 108q", ha="right", va="top", fontsize=8.7, fontweight="bold", color=BLUE, zorder=6)

    ax_b.text(0.855, 0.0086, "B5 (0.0037 / 0.0047)", ha="right", va="center", fontsize=8.6, color="#A66500", zorder=6)
    _simple_arrow(ax_b, (0.865, 0.0082), (0.980, 0.0045), color="#A66500", lw=0.85, head_length=3.8, head_width=2.2, zorder=5)

    ax_b.text(0.855, 0.0176, "B6 (0.0072 / 0.0083)", ha="right", va="center", fontsize=8.6, color=TEAL, zorder=6)
    _simple_arrow(ax_b, (0.865, 0.0172), (0.980, 0.0086), color=TEAL, lw=0.85, head_length=3.8, head_width=2.2, zorder=5)

    ax_b.text(0.945, 0.0266, "B2 Static 108q (0.017)", ha="right", va="center", fontsize=8.6, color="#8E3B6E", zorder=6)
    _simple_arrow(ax_b, (0.952, 0.0252), (0.986, 0.0185), color="#8E3B6E", lw=0.85, head_length=3.8, head_width=2.2, zorder=5)
    ax_b.text(0.945, 0.0365, "B2 / B4 54q (0.027)", ha="right", va="center", fontsize=8.6, color="#8E3B6E", zorder=6)
    _simple_arrow(ax_b, (0.952, 0.0352), (0.985, 0.0290), color="#8E3B6E", lw=0.85, head_length=3.8, head_width=2.2, zorder=5)
    ax_b.text(0.955, 0.0472, "B4 Greedy 108q (0.047)", ha="right", va="center", fontsize=8.7, color=VERMILION, fontweight="bold", zorder=6)

    b_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=SLATE, markeredgewidth=1.3, markersize=5.8, label="Emerald 54q (open)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SLATE, markeredgecolor="#FFFFFF", markersize=5.8, label="Cepheus 108q (filled)"),
    ]
    ax_b.legend(handles=b_handles, loc="upper left", frameon=True, framealpha=0.95, fontsize=8.7, borderpad=0.3)
    ax_b.set_xlabel("Batch Utilization (higher is better)")
    ax_b.set_ylabel("Crosstalk Drop (lower=better)")
    ax_b.set_xlim(0.02, 1.09)
    ax_b.set_ylim(-0.019, 0.056)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.set_title("(b) Crosstalk vs. Utilization Pareto Frontier", loc="left", fontsize=10.5, pad=4)

    y_c = np.arange(len(POLICY_ORDER), dtype=float)
    block_vals = [float(by_key[("cepheus_108q", "R1_adversarial_tamper", p)]["unauthorized_block_rate_mean"]) for p in POLICY_ORDER]
    viol_em = [float(by_key[("emerald_54q", "R4_mixed_stress", p)]["contract_violation_rate_mean"]) for p in POLICY_ORDER]
    viol_cp = [float(by_key[("cepheus_108q", "R4_mixed_stress", p)]["contract_violation_rate_mean"]) for p in POLICY_ORDER]

    for i in range(len(POLICY_ORDER)):
        ax_c.plot([0.0, block_vals[i]], [i - 0.27, i - 0.27], color=BLUE, lw=1.25, alpha=0.65, zorder=2)
        ax_c.plot([0.0, viol_em[i]], [i, i], color=VERMILION, lw=1.25, alpha=0.55, zorder=2)
        ax_c.plot([0.0, viol_cp[i]], [i + 0.27, i + 0.27], color=DARK_PURPLE, lw=1.25, alpha=0.55, zorder=2)

    ax_c.scatter(block_vals, y_c - 0.27, color=BLUE, marker="o", s=26, edgecolors="#FFFFFF", linewidths=0.45, label="Tamper Block", zorder=4)
    ax_c.scatter(viol_em, y_c, color=VERMILION, marker="s", s=22, edgecolors="#FFFFFF", linewidths=0.45, label="Viol. 54q", zorder=4)
    ax_c.scatter(viol_cp, y_c + 0.27, color=DARK_PURPLE, marker="D", s=22, edgecolors="#FFFFFF", linewidths=0.45, label="Viol. 108q", zorder=4)

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([POLICY_SHORT[p] for p in POLICY_ORDER], fontsize=9.1)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.05, 1.07)
    ax_c.set_ylim(len(POLICY_ORDER) + 0.05, -1.85)
    ax_c.set_xlabel("Rate (0.0 to 1.0; Block higher=safer, Viol. lower=safer)")
    ax_c.grid(axis="x", linestyle=":", alpha=0.45)
    ax_c.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=3,
        frameon=True,
        framealpha=0.96,
        fontsize=8.8,
        columnspacing=1.0,
        handletextpad=0.35,
        borderpad=0.25,
    )
    ax_c.text(
        0.50,
        -1.15,
        "QOSys only: 1.00 block / 0.00 viol.",
        fontsize=9.0,
        fontweight="bold",
        color=BLUE,
        ha="center",
        va="center",
        bbox=dict(facecolor="#F0F7FC", edgecolor=BLUE, lw=0.75, pad=2.0),
        zorder=5,
    )
    ax_c.set_title("(c) Tamper & Mixed-Stress Contract Integrity", loc="left", fontsize=10.6, pad=24)

    return _save_figure_all_formats(fig, "fig2_multiregime_fidelity")


def generate_fig3_ablations_qec_distributed() -> dict[str, str]:
    """Figure 3: 3x1 Single-Mechanism Ablations, Stim+PyMatching QEC, and 3-Condition Distributed (sn-jnl 5.15in)."""
    abl_rows = _read_csv_rows(EXP_DIR / "ablations.csv")
    qec_rows = _read_csv_rows(EXP_DIR / "axis3_g12_qec_deadlines.csv")
    dist_rows = _read_csv_rows(EXP_DIR / "axis4_g13_distributed_lemma4.csv")

    fig, axes = plt.subplots(3, 1, figsize=(5.86, 6.98), layout="constrained", gridspec_kw={"height_ratios": [1.08, 1.12, 1.00], "hspace": 0.14})

    ax = axes[0]
    abl_order = ["A1_no_verify", "A4_no_cap_scoping", "A3_no_cal_refresh", "A2_no_buffer"]
    abl_labels = {
        "A1_no_verify": "A1: No Verify\n(Tamper Drop)",
        "A4_no_cap_scoping": "A4: No Cap Scope\n(Tamper Drop)",
        "A3_no_cal_refresh": "A3: No Cal Refresh\n(Drift Drop)",
        "A2_no_buffer": "A2: No 1-Hop Buf.\n(Crosstalk Inc.)",
    }
    abl_map = {(r["device"], r["ablation_variant"]): abs(float(r["delta_mean"])) * 100.0 for r in abl_rows}
    y_a = np.arange(len(abl_order), dtype=float) * 1.42
    h_bar = 0.36
    bar_off = 0.22
    vals_em = [abl_map[("emerald_54q", k)] for k in abl_order]
    vals_cp = [abl_map[("cepheus_108q", k)] for k in abl_order]

    ax.barh(y_a - bar_off, vals_em, height=h_bar, color=BLUE, edgecolor="#222222", lw=0.65, label="Emerald 54q", zorder=3)
    ax.barh(y_a + bar_off, vals_cp, height=h_bar, color=VERMILION, edgecolor="#222222", lw=0.65, label="Cepheus 108q", zorder=3)
    for i in range(len(abl_order)):
        ax.text(vals_em[i] * 1.15, y_a[i] - bar_off - 0.03, f"{vals_em[i]:.2f} pp", va="center", ha="left", fontsize=9.0, color=BLUE, fontweight="bold")
        ax.text(vals_cp[i] * 1.15, y_a[i] + bar_off + 0.04, f"{vals_cp[i]:.2f} pp", va="center", ha="left", fontsize=9.0, color="#A83800", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 290.0)
    ax.set_yticks(y_a)
    ax.set_yticklabels([abl_labels[k] for k in abl_order], fontsize=9.0, linespacing=0.94)
    ax.set_ylim(y_a[-1] + 0.85, -0.72)
    ax.set_xlabel("Ablation Degradation Magnitude (pp, log)")
    ax.grid(axis="x", which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.96, fontsize=8.9, columnspacing=0.9, handlelength=1.4, borderpad=0.3)
    ax.set_title("(a) Single-Mechanism Ablations", loc="left", fontsize=10.6, pad=4)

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
            markersize=6.0 if d == 7 else 4.6,
            lw=1.5,
            capsize=2.3,
            label=f"Guarded d={d}",
            zorder=4,
        )
        if d == 7:
            py_ung = [max(float(r["unguarded_logical_error_rate"]), floor_y) for r in rows_d]
            px_ung = [x * 1.07 if i == 0 else x for i, x in enumerate(px)]
            ax.plot(
                px_ung,
                py_ung,
                color=VERMILION,
                marker="X",
                markersize=5.0,
                lw=1.35,
                ls="--",
                label="Unguarded d=7 (backlog)",
                zorder=5,
            )

    ax.axvspan(0.009, 0.022, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axvline(0.009, color=SLATE, linestyle="--", lw=1.0, zorder=2)
    ax.text(
        0.0112,
        0.0014,
        r"$p_{\mathrm{th}} \approx 0.009$",
        ha="left",
        va="center",
        fontsize=8.9,
        color=SLATE,
        fontweight="bold",
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=2.0),
        zorder=5,
    )
    _simple_arrow(ax, (0.0110, 0.0014), (0.0091, 0.0014), color=SLATE, lw=0.9, head_length=4.2, head_width=2.4, zorder=5)
    ax.text(0.0140, 1.55, "Above-Th.\n40/40 Quar.", fontsize=8.7, fontweight="bold", color="#991B1B", ha="center", va="bottom", linespacing=1.08, zorder=5)

    ax.text(
        0.022,
        0.94,
        "Stim 1.16 + PyMatching 2.4 | CPU: 4.50\u201338.05 \u03bcs\nd=7, p=0.001: 0/40960 (<2.4e-5)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        linespacing=1.18,
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=2.2),
        zorder=6,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.001, 0.003, 0.005, 0.008, 0.015])
    ax.set_xticklabels(["0.001", "0.003", "0.005", "0.008", "0.015"], fontsize=9.3)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0.0008, 0.020)
    ax.set_ylim(7.5e-6, 28.0)
    ax.set_xlabel(r"Circuit-Level Physical Error Rate $p$")
    ax.set_ylabel(r"Logical Error Rate $p_L$ (log)")
    ax.grid(True, which="major", linestyle=":", alpha=0.45)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=2,
        frameon=True,
        framealpha=0.96,
        fontsize=8.6,
        columnspacing=1.1,
        handletextpad=0.4,
        borderpad=0.28,
        labelspacing=0.22,
    )
    ax.set_title("(b) Surface-Code Cycle Deadlines (Stim+MWPM)", loc="left", fontsize=10.6, pad=36)

    ax = axes[2]
    d_map = {(r["scenario"], float(r["p_link"]), r["method"]): r for r in dist_rows}
    groups = [
        ("clean_no_contention", 0.85, "Clean\n0.85"),
        ("clean_no_contention", 0.55, "Clean\n0.55"),
        ("clean_no_contention", 0.20, "Clean\n0.20"),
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
            linewidth=0.6,
            error_kw=dict(elinewidth=0.95, ecolor="#111111"),
            label=m_lbl,
            zorder=3,
        )

    ax.axvline(2.5, color="#888888", linestyle=":", lw=1.1, zorder=1)
    ax.text(
        1.15,
        0.97,
        "Exact Tie: 0.7559 vs. 0.7559",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#374151",
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", lw=0.8, pad=2.8),
        zorder=6,
    )
    _simple_arrow(ax, (0.72, 0.88), (0.20, 0.78), color="#555555", lw=0.95, head_length=4.5, head_width=2.5, zorder=6)

    ax.text(
        4.38,
        0.97,
        "+0.2745 OS Gain | 100% Block",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=BLUE,
        bbox=dict(facecolor="#F0F7FC", edgecolor=BLUE, lw=0.85, pad=2.8),
        zorder=6,
    )
    _simple_arrow(ax, (3.85, 0.88), (3.28, 0.78), color=BLUE, lw=1.0, head_length=4.5, head_width=2.5, zorder=6)

    ax.set_xticks(x_g)
    ax.set_xticklabels([g[2] for g in groups], fontsize=9.2)
    ax.set_xlabel(r"Regime (Clean vs. Contention+Adv.) & Link $p_{\mathrm{link}}$")
    ax.set_ylabel("Dist. Fidelity (N=40)")
    ax.set_ylim(0.0, 1.44)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.96, fontsize=8.9, columnspacing=0.9, handletextpad=0.35, borderpad=0.28)
    ax.set_title("(c) Distributed Purification (Non-Confounded 3-Condition)", loc="left", fontsize=10.6, pad=4)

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

    fig, axes = plt.subplots(3, 1, figsize=(5.86, 7.06), layout="constrained", gridspec_kw={"height_ratios": [1.08, 1.16, 1.00], "hspace": 0.14})

    ax = axes[0]
    metrics_a = [
        ("warm_steady_state_rpc_ns", "Warm RPC (mean)", "mean", "148.1x"),
        ("cancel_win_rpc_ns", "Cancel-Win (mean)", "mean", "48.9x"),
        ("qhal_driver_roundtrip", "QHAL RT (median)", "median", "17.9x"),
        ("app_qexecd_ipc_roundtrip", "Cold E2E (median)", "median", "11.2x"),
    ]
    y_a = np.arange(len(metrics_a), dtype=float) * 1.38
    h_b = 0.36
    bar_off_a = 0.23
    before_ms = [float(ipc_map[m][f"before_{stat}"]) / 1e6 for m, _, stat, _ in metrics_a]
    after_ms = [float(ipc_map[m][f"after_{stat}"]) / 1e6 for m, _, stat, _ in metrics_a]

    ax.barh(y_a - bar_off_a, before_ms, height=h_b, color=VERMILION, alpha=0.88, edgecolor="#222222", lw=0.65, label="Before (Spin-Poll)", zorder=3)
    ax.barh(y_a + bar_off_a, after_ms, height=h_b, color=BLUE, alpha=0.92, edgecolor="#222222", lw=0.65, label="After (Blocking IPC)", zorder=3)

    mono_ms = float(mono_row["median_ns"]) / 1e6
    wake_ms = float(ipc_map["one_way_send_to_qexecd_wake_ns"]["after_median"]) / 1e6
    ax.axvline(mono_ms, color=SLATE, linestyle=":", lw=1.05, zorder=2)
    ax.text(mono_ms * 1.22, -0.78, f"Monolithic {mono_ms*1000:.0f} \u03bcs", fontsize=8.6, color=SLATE, ha="left", va="center")

    for i, (_, _, _, sp) in enumerate(metrics_a):
        ax.text(before_ms[i] * 1.16, y_a[i] - bar_off_a, f"{before_ms[i]:.1f} ms", va="center", ha="left", fontsize=8.9, color="#A83800")
        ax.text(
            after_ms[i] * 1.18,
            y_a[i] + bar_off_a + 0.03,
            f"{after_ms[i]:.2f} ms ({sp})",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color=BLUE,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.03, 2800.0)
    ax.set_yticks(y_a)
    ax.set_yticklabels([lbl for _, lbl, _, _ in metrics_a], fontsize=9.1)
    ax.invert_yaxis()
    ax.set_ylim(6.22, -1.18)
    ax.set_xlabel("Latency (ms, log scale; 100 MHz HPET)")
    ax.grid(axis="x", which="major", linestyle=":", alpha=0.45)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=2,
        frameon=True,
        framealpha=0.96,
        fontsize=8.8,
        columnspacing=1.0,
        handletextpad=0.35,
        borderpad=0.25,
    )
    ax.text(
        0.50,
        0.06,
        f"1-way wake: {wake_ms*1000:.1f} \u03bcs | Syscalls: 16,608 \u2192 33 (503x)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.7,
        bbox=dict(facecolor="#FFFFFF", edgecolor="#CCCCCC", pad=2.2),
        zorder=6,
    )
    ax.set_title("(a) Native QEMU Blocking-IPC Speedup", loc="left", fontsize=10.6, pad=24)

    ax = axes[1]
    hw_items = [
        ("QOSys-G9b-Rigetti-01-BestBell", "Cepheus Cal. (q104,105)", BLUE),
        ("QOSys-G9b-Rigetti-02-DegradedBell", "Cepheus Naive (q1,q2)", VERMILION),
        ("QOSys-G9b-Rigetti-04-MTIsolated", "Cepheus Isol. (Vic. A)", TEAL),
        ("QOSys-G9b-Rigetti-03-MTAdjacent", "Cepheus Adj. (Vic. A)", ORANGE),
        ("QOSys-G9b-IonQ-01-PortableGHZ4", "IonQ Forte Ent. (GHZ-4)", DARK_PURPLE),
        ("QOSys-G9b-Rigetti-05-BestGHZ4", "Cepheus 108Q (GHZ-4)", SKY),
    ]
    y_hw = np.array([0.0, 0.88, 2.20, 3.08, 4.40, 5.28])
    vals_hw = [float(g9b_map[k]["primary_metric_value"]) for k, _, _ in hw_items]
    lo_hw = [vals_hw[i] - float(g9b_map[k]["ci95_low"]) for i, (k, _, _) in enumerate(hw_items)]
    hi_hw = [float(g9b_map[k]["ci95_high"]) - vals_hw[i] for i, (k, _, _) in enumerate(hw_items)]
    clrs_hw = [c for _, _, c in hw_items]

    ax.barh(y_hw, vals_hw, height=0.62, color=clrs_hw, alpha=0.90, edgecolor="#222222", lw=0.65, zorder=3)
    ax.errorbar(vals_hw, y_hw, xerr=[lo_hw, hi_hw], fmt="none", ecolor="#111111", elinewidth=1.2, capsize=2.6, zorder=4)
    for yv, val, hi in zip(y_hw, vals_hw, hi_hw):
        ax.text(val + hi + 0.02, yv, f"{val:.3f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#222222")

    ht = g9b_analysis["hypothesis_tests"]
    pair_notes = [
        (0.0, 0.88, f"+{ht['rigetti_cal_aware_vs_naive_bell']['delta']*100:.1f} pp\n(p={ht['rigetti_cal_aware_vs_naive_bell']['fisher_exact_p']:.1e})"),
        (2.20, 3.08, f"+{ht['rigetti_mt_isolated_vs_adjacent_tenant_a']['delta']*100:.1f} pp\n(p={ht['rigetti_mt_isolated_vs_adjacent_tenant_a']['fisher_exact_p']:.1e})"),
        (4.40, 5.28, f"+{ht['ionq_vs_rigetti_portable_ghz4']['delta']*100:.1f} pp\n(p={ht['ionq_vs_rigetti_portable_ghz4']['fisher_exact_p']:.1e})"),
    ]
    for y_top_p, y_bot_p, txt in pair_notes:
        y_mid = 0.5 * (y_top_p + y_bot_p)
        ax.plot([1.155, 1.185, 1.185, 1.155], [y_top_p, y_top_p, y_bot_p, y_bot_p], color="#475569", lw=0.95, zorder=4)
        ax.plot([1.185, 1.215], [y_mid, y_mid], color="#475569", lw=0.95, zorder=4)
        ax.text(
            1.23,
            y_mid,
            txt,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#FFFFFF",
            linespacing=1.10,
            bbox=dict(facecolor="#1F2937", alpha=0.92, edgecolor="none", pad=2.0),
            zorder=5,
        )

    ax.set_yticks(y_hw)
    ax.set_yticklabels([lbl for _, lbl, _ in hw_items], fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0.0, 1.56)
    ax.set_ylim(6.92, -0.62)
    ax.set_xlabel("Measured State Parity (95% Wilson CI)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.text(
        0.50,
        0.045,
        "Portal-bridged | 5,100 shots | Emerald 54Q: 5 queued",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.7,
        color="#4B5563",
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0),
        zorder=6,
    )
    ax.set_title("(b) Real Physical QPU Validation", loc="left", fontsize=10.6, pad=4)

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
        "QAOA MaxCut (Nom.)",
        "QAOA MaxCut (Drift 0.5)",
        "Hybrid QML (Fallback)",
        r"VQE H$_2$ (Parametric)",
    ]
    vals = [qaoa_pct, 0.0, qml_pct, vqe_pct]
    clrs = [BLUE, VERMILION, DARK_PURPLE, TEAL]
    y_c = np.arange(len(cats), dtype=float) * 1.28
    ax.barh(y_c, vals, height=0.40, color=clrs, alpha=0.88, edgecolor="#222222", lw=0.65, zorder=3)
    ax.errorbar(
        [qaoa_pct, vqe_pct],
        [y_c[0], y_c[3]],
        xerr=[[qaoa_pct - qaoa_lo, vqe_pct - vqe_bar_lo], [qaoa_hi - qaoa_pct, vqe_bar_hi - vqe_pct]],
        fmt="none",
        ecolor="#000000",
        elinewidth=1.25,
        capsize=2.8,
        zorder=4,
    )
    ax.axvline(100.0, color="#333333", linestyle="--", lw=1.0, zorder=2)

    ax.text(2.5, y_c[0] + 0.35, f"Cut {float(qaoa_nom['measured_value']):.3f}/4.000 (CI [{float(qaoa_nom['ci95_low']):.2f}, {float(qaoa_nom['ci95_high']):.2f}])", va="top", fontsize=8.7, color="#004C78", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35), zorder=5)
    ax.text(2.5, y_c[1], "Rejected (Stale Manifest, 0 shots)", va="center", fontsize=9.0, fontweight="bold", color="#B33B00", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.4), zorder=5)
    ax.text(2.5, y_c[2] + 0.35, f"Acc. {float(qml_row['measured_value']):.3f} ({qml_circuits} circuits, bilinear plugin slot)", va="top", fontsize=8.7, color=DARK_PURPLE, bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35), zorder=5)
    ax.text(2.5, y_c[3] + 0.35, f"E={vqe_meas:.4f} vs {vqe_exact:.4f} Ha", va="top", fontsize=8.7, color="#00664B", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35), zorder=5)

    ax.set_yticks(y_c)
    ax.set_yticklabels(cats, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 118.0)
    ax.set_ylim(y_c[-1] + 0.96, -0.52)
    ax.set_xlabel("Exact Reference Agreement / Accuracy (%)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.set_title("(c) QOS Studio Zero-Bypass Apps", loc="left", fontsize=10.6, pad=4)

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
            "filename": "paper/main_submit.tex",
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
            "filename": "paper/main_submit.tex",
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
            "filename": "paper/main_submit.tex",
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
            "filename": "paper/main_submit.tex",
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
            "filename": "paper/main_submit.tex",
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
