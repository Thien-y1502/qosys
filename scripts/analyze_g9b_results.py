"""Analyze completed G9b real physical-QPU measurement counts with exact statistics."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
from typing import Any

from scipy.stats import fisher_exact

ROOT = pathlib.Path(__file__).resolve().parent.parent
G9B_DIR = ROOT / "evidence" / "g9b"
LEDGER_PATH = G9B_DIR / "g9b_jobs_ledger.json"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def _count_for(counts: dict[str, int], bitstr: str) -> int:
    return int(counts[bitstr]) if bitstr in counts else 0


def hellinger_fidelity(counts: dict[str, int], ideal: dict[str, float]) -> float:
    n = sum(counts.values())
    s = 0.0
    for bitstr, p_id in ideal.items():
        p_emp = _count_for(counts, bitstr) / n
        s += math.sqrt(p_emp * p_id)
    return s * s


def tvd(counts: dict[str, int], ideal: dict[str, float]) -> float:
    n = sum(counts.values())
    keys = set(counts) | set(ideal)
    return 0.5 * sum(
        abs(_count_for(counts, k) / n - (float(ideal[k]) if k in ideal else 0.0))
        for k in keys
    )


def marginal_counts(counts: dict[str, int], indices: tuple[int, ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    for bitstr, c in counts.items():
        key = "".join(bitstr[i] for i in indices)
        out[key] = (out[key] if key in out else 0) + c
    return out


def two_prop_z(k1: int, n1: int, k2: int, n2: int) -> dict[str, float]:
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z_stat = (p1 - p2) / se if se > 0 else 0.0
    _, p_fisher = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return {
        "p1": p1,
        "p2": p2,
        "delta": p1 - p2,
        "rel_error_reduction": ((1.0 - p2) - (1.0 - p1)) / (1.0 - p2) if p2 < 1.0 else 0.0,
        "z_stat": z_stat,
        "fisher_exact_p": float(p_fisher),
    }


def main() -> None:
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    by_name = {j["name"]: j for j in ledger["jobs"]}

    summary: dict[str, Any] = {
        "schema": "qosys.g9b.physical_analysis.v1",
        "evidence_class": "PHYSICAL_QPU",
        "transport_path": "PORTAL_WEB_BRIDGED",
        "provider": "Open Quantum (https://www.openquantum.com)",
        "completed_jobs": [],
        "pending_jobs": [],
        "hypothesis_tests": {},
    }

    ideal_bell = {"00": 0.5, "11": 0.5}
    ideal_ghz4 = {"0000": 0.5, "1111": 0.5}
    ideal_mt4 = {"0000": 0.25, "0011": 0.25, "1100": 0.25, "1111": 0.25}

    for j in ledger["jobs"]:
        res = j.get("results")
        if not res or not res.get("counts"):
            summary["pending_jobs"].append(
                {
                    "name": j["name"],
                    "backend": j["backend"],
                    "job_id": j["job_id"],
                    "status": j["status"],
                    "shots": j["shots"],
                    "credits_charged": j["credits_charged"],
                }
            )
            continue
        counts = res["counts"]
        n = sum(counts.values())
        assert n == j["shots"], f"Shot mismatch for {j['name']}: {n} != {j['shots']}"
        rec: dict[str, Any] = {
            "name": j["name"],
            "backend": j["backend"],
            "job_id": j["job_id"],
            "shots": n,
            "credits_charged": j["credits_charged"],
            "disable_qubit_rewiring": j["disable_qubit_rewiring"],
            "submitted_at": j.get("submitted_at"),
            "completed_at": j.get("completed_at"),
            "counts": counts,
            "counts_sha256": hashlib.sha256(
                json.dumps(counts, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
        if "Bell" in j["name"]:
            k_succ = _count_for(counts, "00") + _count_for(counts, "11")
            ci = wilson_ci(k_succ, n)
            rec["bell_parity_prob"] = k_succ / n
            rec["bell_parity_ci95"] = list(ci)
            rec["hellinger_fidelity"] = hellinger_fidelity(counts, ideal_bell)
            rec["tvd"] = tvd(counts, ideal_bell)
        elif "GHZ4" in j["name"]:
            k_succ = _count_for(counts, "0000") + _count_for(counts, "1111")
            ci = wilson_ci(k_succ, n)
            rec["ghz4_parity_prob"] = k_succ / n
            rec["ghz4_parity_ci95"] = list(ci)
            rec["hellinger_fidelity"] = hellinger_fidelity(counts, ideal_ghz4)
            rec["tvd"] = tvd(counts, ideal_ghz4)
        elif "MT" in j["name"]:
            k_joint = (
                _count_for(counts, "0000")
                + _count_for(counts, "0011")
                + _count_for(counts, "1100")
                + _count_for(counts, "1111")
            )
            ma = marginal_counts(counts, (0, 1))
            mb = marginal_counts(counts, (2, 3))
            ka = _count_for(ma, "00") + _count_for(ma, "11")
            kb = _count_for(mb, "00") + _count_for(mb, "11")
            rec["joint_parity_prob"] = k_joint / n
            rec["joint_parity_ci95"] = list(wilson_ci(k_joint, n))
            rec["joint_hellinger_fidelity"] = hellinger_fidelity(counts, ideal_mt4)
            rec["joint_tvd"] = tvd(counts, ideal_mt4)
            rec["tenant_a_counts"] = ma
            rec["tenant_a_bell_prob"] = ka / n
            rec["tenant_a_bell_ci95"] = list(wilson_ci(ka, n))
            rec["tenant_a_hellinger"] = hellinger_fidelity(ma, ideal_bell)
            rec["tenant_a_tvd"] = tvd(ma, ideal_bell)
            rec["tenant_b_counts"] = mb
            rec["tenant_b_bell_prob"] = kb / n
            rec["tenant_b_bell_ci95"] = list(wilson_ci(kb, n))
            rec["tenant_b_hellinger"] = hellinger_fidelity(mb, ideal_bell)
            rec["tenant_b_tvd"] = tvd(mb, ideal_bell)
        summary["completed_jobs"].append(rec)

    comp = {r["name"]: r for r in summary["completed_jobs"]}

    # Rigetti Hypothesis Tests
    if "QOSys-G9b-Rigetti-01-BestBell" in comp and "QOSys-G9b-Rigetti-02-DegradedBell" in comp:
        r1 = comp["QOSys-G9b-Rigetti-01-BestBell"]
        r2 = comp["QOSys-G9b-Rigetti-02-DegradedBell"]
        k1 = r1["counts"]["00"] + r1["counts"]["11"]
        k2 = r2["counts"]["00"] + r2["counts"]["11"]
        summary["hypothesis_tests"]["rigetti_cal_aware_vs_naive_bell"] = two_prop_z(
            k1, r1["shots"], k2, r2["shots"]
        )

    if "QOSys-G9b-Rigetti-04-MTIsolated" in comp and "QOSys-G9b-Rigetti-03-MTAdjacent" in comp:
        riso = comp["QOSys-G9b-Rigetti-04-MTIsolated"]
        radj = comp["QOSys-G9b-Rigetti-03-MTAdjacent"]
        ka_iso = riso["tenant_a_counts"]["00"] + riso["tenant_a_counts"]["11"]
        ka_adj = radj["tenant_a_counts"]["00"] + radj["tenant_a_counts"]["11"]
        kb_iso = riso["tenant_b_counts"]["00"] + riso["tenant_b_counts"]["11"]
        kb_adj = radj["tenant_b_counts"]["00"] + radj["tenant_b_counts"]["11"]
        kj_iso = round(riso["joint_parity_prob"] * riso["shots"])
        kj_adj = round(radj["joint_parity_prob"] * radj["shots"])
        summary["hypothesis_tests"]["rigetti_mt_isolated_vs_adjacent_tenant_a"] = two_prop_z(
            ka_iso, riso["shots"], ka_adj, radj["shots"]
        )
        summary["hypothesis_tests"]["rigetti_mt_isolated_vs_adjacent_tenant_b"] = two_prop_z(
            kb_iso, riso["shots"], kb_adj, radj["shots"]
        )
        summary["hypothesis_tests"]["rigetti_mt_isolated_vs_adjacent_joint"] = two_prop_z(
            kj_iso, riso["shots"], kj_adj, radj["shots"]
        )

    # Emerald Hypothesis Tests (if completed)
    if "QOSys-G9b-Emerald-01-BestBell" in comp and "QOSys-G9b-Emerald-02-DegradedBell" in comp:
        e1 = comp["QOSys-G9b-Emerald-01-BestBell"]
        e2 = comp["QOSys-G9b-Emerald-02-DegradedBell"]
        k1 = _count_for(e1["counts"], "00") + _count_for(e1["counts"], "11")
        k2 = _count_for(e2["counts"], "00") + _count_for(e2["counts"], "11")
        summary["hypothesis_tests"]["emerald_cal_aware_vs_naive_bell"] = two_prop_z(
            k1, e1["shots"], k2, e2["shots"]
        )
    if "QOSys-G9b-Emerald-04-MTIsolated" in comp and "QOSys-G9b-Emerald-03-MTAdjacent" in comp:
        eiso = comp["QOSys-G9b-Emerald-04-MTIsolated"]
        eadj = comp["QOSys-G9b-Emerald-03-MTAdjacent"]
        ka_iso = _count_for(eiso["tenant_a_counts"], "00") + _count_for(eiso["tenant_a_counts"], "11")
        ka_adj = _count_for(eadj["tenant_a_counts"], "00") + _count_for(eadj["tenant_a_counts"], "11")
        kj_iso = round(eiso["joint_parity_prob"] * eiso["shots"])
        kj_adj = round(eadj["joint_parity_prob"] * eadj["shots"])
        summary["hypothesis_tests"]["emerald_mt_isolated_vs_adjacent_tenant_a"] = two_prop_z(
            ka_iso, eiso["shots"], ka_adj, eadj["shots"]
        )
        summary["hypothesis_tests"]["emerald_mt_isolated_vs_adjacent_joint"] = two_prop_z(
            kj_iso, eiso["shots"], kj_adj, eadj["shots"]
        )

    # Cross-architecture portability (IonQ Forte Enterprise 36Q vs Rigetti Cepheus-1-108Q 4q GHZ)
    if "QOSys-G9b-IonQ-01-PortableGHZ4" in comp and "QOSys-G9b-Rigetti-05-BestGHZ4" in comp:
        iq = comp["QOSys-G9b-IonQ-01-PortableGHZ4"]
        rg = comp["QOSys-G9b-Rigetti-05-BestGHZ4"]
        ki = _count_for(iq["counts"], "0000") + _count_for(iq["counts"], "1111")
        kr = _count_for(rg["counts"], "0000") + _count_for(rg["counts"], "1111")
        summary["hypothesis_tests"]["ionq_vs_rigetti_portable_ghz4"] = two_prop_z(
            ki, iq["shots"], kr, rg["shots"]
        )

    # Export traceable CSV summary for figures and paper tables
    csv_path = G9B_DIR / "g9b_physical_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "job_name", "backend", "job_id", "status", "shots", "credits_charged",
            "disable_qubit_rewiring", "primary_metric_name", "primary_metric_value",
            "ci95_low", "ci95_high", "hellinger_fidelity", "tvd",
            "tenant_a_bell_prob", "tenant_b_bell_prob",
            "joint_parity_prob", "joint_ci95_low", "joint_ci95_high",
            "joint_hellinger_fidelity", "joint_tvd", "counts_sha256",
        ])
        for rec in summary["completed_jobs"]:
            if "bell_parity_prob" in rec:
                mname = "bell_parity_prob"
                mval = rec["bell_parity_prob"]
                ci_lo, ci_hi = rec["bell_parity_ci95"]
                hf, tv = rec["hellinger_fidelity"], rec["tvd"]
                ta, tb = "", ""
                jp, jlo, jhi, jhf, jtv = "", "", "", "", ""
            elif "ghz4_parity_prob" in rec:
                mname = "ghz4_parity_prob"
                mval = rec["ghz4_parity_prob"]
                ci_lo, ci_hi = rec["ghz4_parity_ci95"]
                hf, tv = rec["hellinger_fidelity"], rec["tvd"]
                ta, tb = "", ""
                jp, jlo, jhi, jhf, jtv = "", "", "", "", ""
            else:
                mname = "tenant_a_bell_prob"
                mval = rec["tenant_a_bell_prob"]
                ci_lo, ci_hi = rec["tenant_a_bell_ci95"]
                hf, tv = rec["tenant_a_hellinger"], rec["tenant_a_tvd"]
                ta, tb = f"{rec['tenant_a_bell_prob']:.6f}", f"{rec['tenant_b_bell_prob']:.6f}"
                jp = f"{rec['joint_parity_prob']:.6f}"
                jlo, jhi = f"{rec['joint_parity_ci95'][0]:.6f}", f"{rec['joint_parity_ci95'][1]:.6f}"
                jhf, jtv = f"{rec['joint_hellinger_fidelity']:.6f}", f"{rec['joint_tvd']:.6f}"
            w.writerow([
                rec["name"], rec["backend"], rec["job_id"], "Completed", rec["shots"],
                rec["credits_charged"], rec["disable_qubit_rewiring"], mname,
                f"{mval:.6f}", f"{ci_lo:.6f}", f"{ci_hi:.6f}", f"{hf:.6f}", f"{tv:.6f}",
                ta, tb, jp, jlo, jhi, jhf, jtv, rec["counts_sha256"],
            ])

    out_path = G9B_DIR / "g9b_physical_analysis.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["hypothesis_tests"], indent=2))
    print(f"Completed: {len(summary['completed_jobs'])}, Pending: {len(summary['pending_jobs'])}")
    print(f"Exported CSV: {csv_path}")


if __name__ == "__main__":
    main()
