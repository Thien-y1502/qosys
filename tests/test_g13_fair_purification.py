"""Tests for G13 non-confounded 3-condition distributed purification & G3 Lemma 4 evaluation."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from qosys_eval.g13 import (
    METHOD_MATCHED_PURIFIED,
    METHOD_QOSYS_PURIFIED,
    METHOD_UNPURIFIED,
    bennett_purify_fidelity,
    run_g13_distributed_benchmark,
    werner_swap_fidelity,
    werner_t2_decay,
)


def test_exact_werner_t2_bennett_and_swap_physics() -> None:
    """Verify exact analytical properties of Werner T2 decay, Bennett (1996) purification, and 2-hop swap."""
    # Bennett (1996) purification improves Werner fidelity strictly above F > 0.5 and fixes F = 0.5, 1.0
    assert math.isclose(bennett_purify_fidelity(0.5, 0.5), 0.5, abs_tol=1e-12)
    assert math.isclose(bennett_purify_fidelity(1.0, 1.0), 1.0, abs_tol=1e-12)
    for f_in in (0.60, 0.75, 0.84, 0.92):
        f_out = bennett_purify_fidelity(f_in, f_in)
        assert f_in < f_out < 1.0

    # Werner T2 decay: zero wait preserves fidelity; long wait decays monotonically toward 0.25
    assert math.isclose(werner_t2_decay(0.85, 0.0, 10_000_000.0), 0.85, abs_tol=1e-12)
    f_1ms = werner_t2_decay(0.85, 1_000_000.0, 10_000_000.0)
    f_5ms = werner_t2_decay(0.85, 5_000_000.0, 10_000_000.0)
    assert 0.25 < f_5ms < f_1ms < 0.85

    # Exact 2-hop Werner swap product
    assert math.isclose(werner_swap_fidelity(1.0, 1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(werner_swap_fidelity(0.25, 0.90), 0.25, abs_tol=1e-12)
    f_swap = werner_swap_fidelity(0.84, 0.84)
    expected_swap = 0.25 + 0.75 * (((4.0 * 0.84 - 1.0) / 3.0) ** 2)
    assert math.isclose(f_swap, expected_swap, abs_tol=1e-12)


def test_g13_non_confounded_three_condition_decomposition(tmp_path: Path) -> None:
    """Verify fair 3-condition comparison cleanly separates Bennett purification from OS mechanisms."""
    res = run_g13_distributed_benchmark(output_dir=tmp_path, quick=True)
    assert res["lemma_4_verified"] is True
    assert res["evidence_class"] == "REMOTE_PROTOCOL_EMULATION"
    # 2 scenarios x 3 p_link regimes x 3 methods = 18 rows
    assert len(res["rows"]) == 18
    assert len(res["contribution_decomposition"]) == 6
    assert len(res["paired_tests"]) == 12

    by_key = {(r["scenario"], r["p_link"], r["method"]): r for r in res["rows"]}
    decomp_by_key = {(d["scenario"], d["p_link"]): d for d in res["contribution_decomposition"]}

    # 1. Matched pair budget between QNodeOS+MatchedPurification and QOSys+MatchedPurification
    for scenario in ("clean_no_contention", "contention_and_adversarial"):
        for p_link in (0.85, 0.55, 0.20):
            r_mp = by_key[(scenario, p_link, METHOD_MATCHED_PURIFIED)]
            r_q = by_key[(scenario, p_link, METHOD_QOSYS_PURIFIED)]
            assert r_mp["pair_budget_per_hop"] == r_q["pair_budget_per_hop"]
            assert r_mp["purification_enabled"] == r_q["purification_enabled"]
            assert math.isclose(r_mp["bell_pairs_generated"], r_q["bell_pairs_generated"], abs_tol=1e-12)
            assert math.isclose(r_mp["bell_pairs_consumed"], r_q["bell_pairs_consumed"], abs_tol=1e-12)

    # 2. HONEST CLEAN NON-CONTENTION TIE: QOSys + Matched Purification MUST tie QNodeOS + Matched Purification!
    for p_link in (0.85, 0.55, 0.20):
        d_clean = decomp_by_key[("clean_no_contention", p_link)]
        assert d_clean["os_ties_on_clean_non_contention"] is True
        assert abs(d_clean["os_matched_fidelity_delta"]) < 1e-12
        r_q_clean = by_key[("clean_no_contention", p_link, METHOD_QOSYS_PURIFIED)]
        assert r_q_clean["p_value"] == 1.0
        assert r_q_clean["cliffs_delta"] == 0.0

    # Algorithmic Bennett purification itself drives the clean fidelity gain at p_link in (0.85, 0.55)
    for p_link in (0.85, 0.55):
        d_clean = decomp_by_key[("clean_no_contention", p_link)]
        assert d_clean["algorithmic_purification_fidelity_delta"] > 0.02
        r_mp_clean = by_key[("clean_no_contention", p_link, METHOD_MATCHED_PURIFIED)]
        assert r_mp_clean["p_value"] < 1e-4

    # 3. TRUE OS CONTRIBUTION UNDER CONTENTION & ADVERSARIAL LEASE ATTACKS
    for p_link in (0.85, 0.55, 0.20):
        d_cont = decomp_by_key[("contention_and_adversarial", p_link)]
        assert d_cont["os_ties_on_clean_non_contention"] is False
        assert d_cont["os_matched_fidelity_delta"] > 0.08

        r_q = by_key[("contention_and_adversarial", p_link, METHOD_QOSYS_PURIFIED)]
        r_mp = by_key[("contention_and_adversarial", p_link, METHOD_MATCHED_PURIFIED)]
        r_u = by_key[("contention_and_adversarial", p_link, METHOD_UNPURIFIED)]

        assert r_q["p_value"] < 1e-4
        assert r_q["distributed_fidelity"] > r_mp["distributed_fidelity"]
        assert r_q["lemma_4_verified"] is True
        assert r_q["cross_node_escalation_blocked_rate"] == 1.0
        assert r_q["unauthorized_node_blocked_rate"] == 1.0
        assert r_q["handoff_revocation_rate"] == 1.0
        assert r_q["unauthorized_state_corruption_rate"] == 0.0

        # Baselines must NOT inherit QOSys's Lemma 4 security rates
        assert r_mp["lemma_4_verified"] is False
        assert r_mp["cross_node_escalation_blocked_rate"] == 0.0
        assert r_mp["handoff_revocation_rate"] == 0.0
        assert r_mp["unauthorized_state_corruption_rate"] == 1.0
        assert r_u["lemma_4_verified"] is False

    # 4. Severe partition negative regime p_link=0.20 triggers fail-closed aborts
    assert by_key[("clean_no_contention", 0.20, METHOD_QOSYS_PURIFIED)]["fail_closed_abort_rate"] > 0.0

    # 5. CSV output matches rows
    csv_path = tmp_path / "axis4_g13_distributed_lemma4.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 18
    assert {r["method"] for r in csv_rows} == {METHOD_UNPURIFIED, METHOD_MATCHED_PURIFIED, METHOD_QOSYS_PURIFIED}
