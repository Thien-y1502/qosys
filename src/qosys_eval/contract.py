"""Frozen Experiment Contract loader and matched-budget validator for QOSys M3 evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT_PATH = REPO_ROOT / "experiments" / "experiment_contract.json"

EXPECTED_AXIS_IDS = (
    "axis_1_g10_noise_drift_calibration",
    "axis_2_g11_multitenant_isolation_security",
    "axis_3_g12_qec_cycle_deadlines",
    "axis_4_g13_distributed_entanglement_lemma4",
    "axis_5_measured_qemu_overhead",
)

EXPECTED_BASELINE_IDS = (
    "B1_trust_driver",
    "B2_coarse_queue",
    "B3_monolithic_python",
    "B4_fifo_greedy_packing",
    "B5_qos_style",
    "B6_hyperq_style",
)

ALL_METHODS = ("QOSys",) + EXPECTED_BASELINE_IDS
ABLATION_VARIANTS = (
    "ablation_no_cap_scoping",
    "ablation_no_zero_trust_qhal",
    "ablation_no_drift_crosstalk_sched",
)


def load_experiment_contract(contract_path: Path | None = None) -> dict[str, Any]:
    path = Path(contract_path) if contract_path is not None else DEFAULT_CONTRACT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Frozen Experiment Contract missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_experiment_contract(data)
    return data


def validate_experiment_contract(contract: dict[str, Any]) -> None:
    if contract.get("contract_version") != "qosys.eval.contract.v1":
        raise ValueError(f"Unexpected contract_version: {contract.get('contract_version')!r}")
    axes = contract.get("axes", [])
    if len(axes) != 5:
        raise ValueError(f"Contract must define exactly 5 axes, got {len(axes)}")
    axis_ids = tuple(a.get("axis_id") for a in axes)
    if axis_ids != EXPECTED_AXIS_IDS:
        raise ValueError(f"Unexpected axis IDs: {axis_ids}")

    baselines = contract.get("baselines", [])
    if len(baselines) != 6:
        raise ValueError(f"Contract must define exactly 6 baselines, got {len(baselines)}")
    baseline_ids = tuple(b.get("id") for b in baselines)
    if baseline_ids != EXPECTED_BASELINE_IDS:
        raise ValueError(f"Unexpected baseline IDs: {baseline_ids}")

    budgets = contract.get("matched_budgets", {})
    for flag in (
        "equal_shots_across_methods",
        "equal_tuning_budget_across_methods",
        "equal_qubit_topology_across_methods",
        "equal_calibration_information_budget",
    ):
        if budgets.get(flag) is not True:
            raise ValueError(f"Matched-budget requirement {flag!r} must be True")

    if "n_episodes_frozen" not in contract or "n_episodes_quick" not in contract:
        raise ValueError("Contract must explicitly specify n_episodes_frozen and n_episodes_quick")
    n_frozen = int(contract["n_episodes_frozen"])
    n_quick = int(contract["n_episodes_quick"])
    if n_frozen < 30 or n_quick < 30:
        raise ValueError(f"Episode counts must be >= 30 (got frozen={n_frozen}, quick={n_quick})")

    seeds = contract.get("seeds", {})
    ep_seeds = seeds.get("episode_seeds", [])
    if len(ep_seeds) < n_frozen:
        raise ValueError(f"Need at least {n_frozen} episode_seeds, got {len(ep_seeds)}")
