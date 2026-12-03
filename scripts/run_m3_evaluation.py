"""Run the frozen Milestone 3 5-axis x 6-baseline scientific evaluation (N=40 paired episodes)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qosys_eval.runner import run_full_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run QOSys M3 evaluation across G10-G13 and QEMU overhead.")
    parser.add_argument("--quick", action="store_true", help="Run quick N=30 validation mode.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to experiments/ for frozen N=40 runs; uses temp dir if --quick without --output-dir).",
    )
    args = parser.parse_args()

    effective_out = (
        args.output_dir
        if args.output_dir is not None
        else (None if args.quick else REPO_ROOT / "experiments")
    )
    summary = run_full_evaluation(output_dir=effective_out, quick=bool(args.quick))
    ba = summary["qemu_overhead"].get("blocking_ipc_before_vs_after") or {}
    print(
        json.dumps(
            {
                "contract_version": summary["contract_version"],
                "hardening_schema_version": summary.get("hardening_schema_version"),
                "n_episodes": summary["n_episodes"],
                "quick_mode": summary["quick_mode"],
                "g10_g11_devices": summary["g10_g11"]["devices"],
                "g10_g11_shots": summary["g10_g11"]["shots_per_circuit"],
                "g10_g11_summary_rows": len(summary["rows"]),
                "paired_tests": len(summary["paired_tests"]),
                "ablations": len(summary["ablations"]),
                "g12_decoder_engine": summary["g12"]["decoder_engine"],
                "g12_stim_version": summary["g12"]["stim_version"],
                "g12_pymatching_version": summary["g12"]["pymatching_version"],
                "g12_rows": len(summary["g12"]["rows"]),
                "g13_rows": len(summary["g13"]["rows"]),
                "g13_lemma_4_verified": summary["g13"]["lemma_4_verified"],
                "qemu_e2e_median_ns": summary["qemu_overhead"]["qemu_e2e_median_ns"],
                "monolithic_python_median_ns": summary["qemu_overhead"]["monolithic_python_median_ns"],
                "ratio_vs_monolithic": summary["qemu_overhead"]["ratio_vs_monolithic"],
                "blocking_ipc_warm_rpc_speedup_mean_x": (ba.get("warm_steady_state_rpc") or {}).get("speedup_mean_x"),
                "blocking_ipc_cold_rpc_speedup_median_x": (ba.get("cold_first_request_rpc") or {}).get("speedup_median_x"),
                "blocking_ipc_one_way_wake_median_ns": (ba.get("one_way_ipc_wake_cr3_switch") or {}).get("send_to_qexecd_wake_median_ns"),
                "negative_cases": [c["id"] for c in summary["negative_cases"]],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
