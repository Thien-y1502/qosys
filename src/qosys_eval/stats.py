"""Statistical testing, multiple-comparison correction, effect sizes, and bootstrap CIs."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats as scipy_stats


def _as_float_array(values: Sequence[float], name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def wilcoxon_paired_test(x: Sequence[float], y: Sequence[float]) -> dict[str, float | int | str]:
    """Two-sided paired Wilcoxon signed-rank test with exact zero-difference guard."""
    ax = _as_float_array(x, "x")
    ay = _as_float_array(y, "y")
    if ax.size != ay.size:
        raise ValueError(f"Paired arrays must have equal length ({ax.size} != {ay.size})")
    diff = ax - ay
    if np.allclose(diff, 0.0, atol=1e-15, rtol=0.0):
        return {
            "test": "wilcoxon_signed_rank",
            "statistic": 0.0,
            "p_value": 1.0,
            "n_paired": int(ax.size),
        }
    res = scipy_stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not math.isfinite(stat):
        stat = 0.0
    if not math.isfinite(pval):
        pval = 1.0
    pval = min(1.0, max(0.0, pval))
    return {
        "test": "wilcoxon_signed_rank",
        "statistic": stat,
        "p_value": pval,
        "n_paired": int(ax.size),
    }


def mann_whitney_u_test(x: Sequence[float], y: Sequence[float]) -> dict[str, float | int | str]:
    """Two-sided unpaired Mann-Whitney U test for independent unequal-sample groups."""
    ax = _as_float_array(x, "x")
    ay = _as_float_array(y, "y")
    res = scipy_stats.mannwhitneyu(ax, ay, alternative="two-sided")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not math.isfinite(stat):
        stat = 0.0
    if not math.isfinite(pval):
        pval = 1.0
    pval = min(1.0, max(0.0, pval))
    return {
        "test": "mann_whitney_u",
        "statistic": stat,
        "p_value": pval,
        "n_x": int(ax.size),
        "n_y": int(ay.size),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if not math.isfinite(p):
            raise ValueError(f"Non-finite p-value at index {orig_idx}: {p}")
        scaled = (m - rank) * p
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = min(1.0, max(0.0, running_max))
    return adjusted


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1.0, 1.0]."""
    ax = _as_float_array(x, "x")
    ay = _as_float_array(y, "y")
    diff_matrix = ax[:, None] - ay[None, :]
    gt = float(np.sum(diff_matrix > 1e-15))
    lt = float(np.sum(diff_matrix < -1e-15))
    delta = (gt - lt) / float(ax.size * ay.size)
    return float(max(-1.0, min(1.0, delta)))


def hedges_g_detail(x: Sequence[float], y: Sequence[float]) -> dict[str, float | bool | str | None]:
    """Small-sample bias-corrected Hedges' g with honest zero-pooled-variance status."""
    ax = _as_float_array(x, "x")
    ay = _as_float_array(y, "y")
    n1, n2 = ax.size, ay.size
    if n1 < 2 or n2 < 2:
        return {
            "hedges_g": None,
            "hedges_g_defined": False,
            "hedges_g_note": "undefined_insufficient_sample_size",
        }
    v1 = float(np.var(ax, ddof=1))
    v2 = float(np.var(ay, ddof=1))
    denom_df = n1 + n2 - 2
    pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / float(denom_df)
    diff_mean = float(np.mean(ax) - np.mean(ay))
    if pooled_var <= 1e-30:
        if abs(diff_mean) <= 1e-15:
            return {
                "hedges_g": 0.0,
                "hedges_g_defined": True,
                "hedges_g_note": "identical_zero_variance_groups",
            }
        return {
            "hedges_g": None,
            "hedges_g_defined": False,
            "hedges_g_note": "undefined_zero_pooled_variance",
        }
    d = diff_mean / math.sqrt(pooled_var)
    correction = 1.0 - (3.0 / (4.0 * denom_df - 1.0))
    g = d * correction
    if not math.isfinite(g):
        return {
            "hedges_g": None,
            "hedges_g_defined": False,
            "hedges_g_note": "undefined_non_finite",
        }
    return {
        "hedges_g": float(g),
        "hedges_g_defined": True,
        "hedges_g_note": "ok",
    }


def hedges_g(x: Sequence[float], y: Sequence[float]) -> float:
    """Small-sample bias-corrected Hedges' g (returns NaN when pooled variance is zero and means differ)."""
    info = hedges_g_detail(x, y)
    if info["hedges_g_defined"] and info["hedges_g"] is not None:
        return float(info["hedges_g"])
    return float("nan")


def bootstrap_diff_ci_95(
    x: Sequence[float],
    y: Sequence[float],
    *,
    seed: int = 20261202,
    n_boot: int = 2000,
) -> dict[str, float | int]:
    """Two-sample percentile 95% bootstrap CI for mean(x) - mean(y) without pairing unequal samples."""
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    ax = _as_float_array(x, "x")
    ay = _as_float_array(y, "y")
    mean_diff = float(np.mean(ax) - np.mean(ay))
    median_diff = float(np.median(ax) - np.median(ay))
    if np.allclose(ax, ax[0], atol=1e-15, rtol=0.0) and np.allclose(ay, ay[0], atol=1e-15, rtol=0.0):
        return {
            "low": mean_diff,
            "high": mean_diff,
            "mean": mean_diff,
            "median": median_diff,
            "n_x": int(ax.size),
            "n_y": int(ay.size),
        }
    rng = np.random.default_rng(int(seed))
    idx_x = rng.integers(0, ax.size, size=(int(n_boot), ax.size))
    idx_y = rng.integers(0, ay.size, size=(int(n_boot), ay.size))
    boot_diffs = np.mean(ax[idx_x], axis=1) - np.mean(ay[idx_y], axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    lo_f, hi_f = float(lo), float(hi)
    if lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    return {
        "low": lo_f,
        "high": hi_f,
        "mean": mean_diff,
        "median": median_diff,
        "n_x": int(ax.size),
        "n_y": int(ay.size),
    }


def bootstrap_ci_95(
    values: Sequence[float],
    *,
    seed: int = 20261202,
    n_boot: int = 2000,
) -> dict[str, float | int]:
    """Deterministic percentile 95% bootstrap confidence interval for the mean, plus median & IQR."""
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    arr = _as_float_array(values, "values")
    n = arr.size
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    iqr_val = float(q75 - q25)

    if np.allclose(arr, arr[0], atol=1e-15, rtol=0.0):
        return {
            "low": mean_val,
            "high": mean_val,
            "mean": mean_val,
            "median": median_val,
            "iqr": iqr_val,
            "n": int(n),
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    lo_f, hi_f = float(lo), float(hi)
    if lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    return {
        "low": lo_f,
        "high": hi_f,
        "mean": mean_val,
        "median": median_val,
        "iqr": iqr_val,
        "n": int(n),
    }


def jain_fairness_index(throughputs: Sequence[float]) -> float:
    """Compute Jain's fairness index in [0, 1]."""
    arr = np.asarray(throughputs, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    total = float(np.sum(arr))
    sq_total = float(np.sum(arr * arr))
    if sq_total <= 1e-30:
        return 1.0
    val = (total * total) / (float(arr.size) * sq_total)
    return float(max(0.0, min(1.0, val)))
