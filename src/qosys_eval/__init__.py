"""Milestone 3 Scientific Evaluation Package (`G10–G13`) for QOSys."""

from .contract import load_experiment_contract, validate_experiment_contract
from .g10_g11 import run_g10_g11_benchmark
from .g12 import evaluate_qec_cycle_deadline, run_g12_qec_benchmark
from .g13 import run_g13_distributed_benchmark
from .overhead import measure_qemu_vs_monolithic_overhead
from .runner import run_evaluation, run_full_evaluation
from .stats import (
    bootstrap_ci_95,
    bootstrap_diff_ci_95,
    cliffs_delta,
    hedges_g,
    hedges_g_detail,
    holm_bonferroni,
    mann_whitney_u_test,
    wilcoxon_paired_test,
)

__all__ = [
    "bootstrap_ci_95",
    "bootstrap_diff_ci_95",
    "cliffs_delta",
    "evaluate_qec_cycle_deadline",
    "hedges_g",
    "hedges_g_detail",
    "holm_bonferroni",
    "load_experiment_contract",
    "mann_whitney_u_test",
    "measure_qemu_vs_monolithic_overhead",
    "run_evaluation",
    "run_full_evaluation",
    "run_g10_g11_benchmark",
    "run_g12_qec_benchmark",
    "run_g13_distributed_benchmark",
    "validate_experiment_contract",
    "wilcoxon_paired_test",
]
