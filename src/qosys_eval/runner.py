"""Full 5-axis hardened evaluation runner, CSV/JSON exporter, and SHA-256 provenance generator."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contract import REPO_ROOT, load_experiment_contract
from .g10_g11 import run_g10_g11_benchmark
from .g12 import run_g12_qec_benchmark
from .g13 import run_g13_distributed_benchmark
from .overhead import measure_qemu_vs_monolithic_overhead


DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_full_evaluation(
    output_dir: Path | None = None,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Run all 5 hardened evaluation axes (H1 blocking-IPC G7, H2 Stim+PyMatching G12 & fair G13, H3 Emerald+Cepheus G10-G11)."""
    if output_dir is None:
        if quick:
            with tempfile.TemporaryDirectory(prefix="qosys_eval_quick_") as tmp_dir:
                return _execute_evaluation_to_dir(Path(tmp_dir), quick=True)
        out = DEFAULT_OUTPUT_DIR
        return _execute_evaluation_to_dir(out, quick=False)

    out = Path(output_dir)
    if quick and out.resolve() == DEFAULT_OUTPUT_DIR.resolve():
        raise ValueError(
            "Refusing to overwrite frozen experiments/ directory in quick=True mode; "
            "pass a separate output_dir."
        )
    return _execute_evaluation_to_dir(out, quick=quick)


def _execute_evaluation_to_dir(out: Path, *, quick: bool) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)

    contract = load_experiment_contract()
    n_episodes = int(contract["n_episodes_quick"] if quick else contract["n_episodes_frozen"])
    n_boot = int(
        contract["seeds"]["bootstrap_resamples_quick"]
        if quick
        else contract["seeds"]["bootstrap_resamples_frozen"]
    )
    master_seed = int(contract["seeds"]["master_seed"])

    g10_g11 = run_g10_g11_benchmark(output_dir=out, quick=quick, contract=contract)
    g12 = run_g12_qec_benchmark(output_dir=out, quick=quick, contract=contract)
    g13 = run_g13_distributed_benchmark(output_dir=out, quick=quick, contract=contract)
    overhead = measure_qemu_vs_monolithic_overhead(
        n_episodes=n_episodes,
        output_dir=out,
        seed=master_seed,
        n_boot=n_boot,
    )

    negative_cases = (
        list(g10_g11["negative_cases"])
        + list(g12["negative_cases"])
        + list(g13["negative_cases"])
        + [overhead["negative_case"]]
    )

    # Export negative_cases.csv for direct table reconciliation
    neg_csv_fields = ["id", "axis", "p_value", "effect_size", "n_episodes", "description"]
    with (out / "negative_cases.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=neg_csv_fields)
        writer.writeheader()
        for nc in negative_cases:
            writer.writerow(
                {
                    "id": nc["id"],
                    "axis": nc["axis"],
                    "p_value": nc.get("p_value", 1.0),
                    "effect_size": nc.get("effect_size", 0.0),
                    "n_episodes": nc.get("n_episodes", n_episodes),
                    "description": nc["description"],
                }
            )

    generated_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    summary: dict[str, Any] = {
        "contract_version": contract["contract_version"],
        "hardening_schema_version": "qosys.eval.hardened.h1_h2_h3_h4.v2",
        "frozen_on": contract["frozen_on"],
        "generated_at_utc": generated_utc,
        "quick_mode": bool(quick),
        "n_episodes": n_episodes,
        "independent_statistical_unit": contract["independent_statistical_unit"],
        "statistics_protocol": {
            "paired_test": contract["statistics_protocol"]["paired_test"],
            "unpaired_test_axis5": contract["statistics_protocol"].get("unpaired_test_axis5", "mann_whitney_u"),
            "multiple_comparison_correction": contract["statistics_protocol"]["multiple_comparison_correction"],
            "effect_sizes": contract["statistics_protocol"]["effect_sizes"],
            "ci_method": contract["statistics_protocol"]["confidence_interval"],
            "alpha": contract["statistics_protocol"]["alpha"],
        },
        "matched_budgets": contract["matched_budgets"],
        "axes": contract["axes"],
        "baselines": contract["baselines"],
        "g10_g11": {
            "schema_version": g10_g11["schema_version"],
            "devices": g10_g11["devices"],
            "regimes": g10_g11["regimes"],
            "policies": g10_g11["policies"],
            "ablation_policies": g10_g11["ablation_policies"],
            "n_episodes": g10_g11["n_episodes"],
            "shots_per_circuit": g10_g11["shots_per_circuit"],
            "hardware_provenance": g10_g11["hardware_provenance"],
        },
        "rows": g10_g11["rows"],
        "paired_tests": g10_g11["paired_tests"],
        "ablations": g10_g11["ablations"],
        "g12": {
            "n_episodes": g12["n_episodes"],
            "evidence_class": g12["evidence_class"],
            "decoder_engine": g12["decoder_engine"],
            "stim_version": g12["stim_version"],
            "pymatching_version": g12["pymatching_version"],
            "syndrome_round_period_ns": g12["syndrome_round_period_ns"],
            "rows": g12["rows"],
            "deadline_sweep": g12["deadline_sweep"],
            "paired_tests": g12["paired_tests"],
        },
        "g13": {
            "n_episodes": g13["n_episodes"],
            "evidence_class": g13["evidence_class"],
            "lemma_4_verified": g13["lemma_4_verified"],
            "t2_ns": g13["t2_ns"],
            "contribution_decomposition": g13["contribution_decomposition"],
            "rows": g13["rows"],
            "paired_tests": g13["paired_tests"],
        },
        "qemu_overhead": overhead,
        "negative_cases": negative_cases,
    }

    summary_path = out / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compute SHA-256 provenance manifest for all evaluation artifacts in out
    artifact_names = [
        "experiment_contract.json",
        "eval_summary.json",
        "hardware_calibration_provenance.json",
        "axis1_g10_calibration_drift.csv",
        "axis2_g11_multitenant_isolation.csv",
        "axis3_g12_qec_deadlines.csv",
        "axis4_g13_distributed_lemma4.csv",
        "axis5_qemu_vs_monolithic_overhead.csv",
        "axis5_blocking_ipc_before_after.csv",
        "g10_g11_episodes.csv",
        "ablations.csv",
        "negative_cases.csv",
        "qemu_overhead_summary.csv",
    ]
    hashes: dict[str, dict[str, Any]] = {}
    for name in artifact_names:
        p = out / name
        if p.is_file():
            hashes[name] = {
                "sha256": _sha256_file(p),
                "bytes": int(p.stat().st_size),
            }

    provenance = {
        "manifest_version": "qosys.eval.provenance.v1",
        "hardening_schema_version": "qosys.eval.hardened.h1_h2_h3_h4.v2",
        "generated_on": "2026-12-02",
        "generated_at_utc": generated_utc,
        "contract_version": contract["contract_version"],
        "quick_mode": bool(quick),
        "n_episodes": n_episodes,
        "artifacts": hashes,
    }
    (out / "provenance_sha256.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return summary


run_evaluation = run_full_evaluation
