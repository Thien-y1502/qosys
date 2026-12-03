from __future__ import annotations

import math
import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from qosys_vqpu.contract import ContractError, Operation
from qosys_vqpu.noise import (
    DepolarizingPauliNoise,
    SimulationFault,
    sample_noisy_counts,
)
from qosys_vqpu.simulator import sample_counts, execute_statevector


class NoisyReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bell = (
            Operation("H", (0,)),
            Operation("CX", (0, 1)),
            Operation("MEASURE_ALL", ()),
        )

    def test_versioned_noise_profile_schema_matches_runtime_parser(self) -> None:
        root = Path(__file__).resolve().parents[1]
        schema = json.loads((root / "interfaces/qosys.noise.v1.schema.json").read_text(encoding="utf-8"))
        case = json.loads((root / "experiments/g5/noisy_bell_case.json").read_text(encoding="utf-8"))
        profile = case["model"]
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(profile)
        self.assertEqual(DepolarizingPauliNoise.from_dict(profile).to_dict(), profile)
        invalid = dict(profile, extra="reject")
        with self.assertRaises(ContractError):
            DepolarizingPauliNoise.from_dict(invalid)
        invalid_probability = dict(profile, single_qubit_probability=1.1)
        with self.assertRaises(ValidationError):
            Draft202012Validator(schema).validate(invalid_probability)
        with self.assertRaises(ContractError):
            DepolarizingPauliNoise.from_dict(invalid_probability)

    def test_zero_noise_matches_ideal_seeded_sampling(self) -> None:
        state = execute_statevector(2, self.bell)
        expected = sample_counts(state, 2, 256, 17)
        actual = sample_noisy_counts(
            2, self.bell, 256, DepolarizingPauliNoise(0.0, 0.0),
            noise_seed=900, measurement_seed=17,
        )
        self.assertEqual(actual, expected)

    def test_noise_and_measurement_seeds_replay_independently(self) -> None:
        profile = DepolarizingPauliNoise(0.1, 0.2)
        first = sample_noisy_counts(
            2, self.bell, 512, profile, noise_seed=71, measurement_seed=81
        )
        replay = sample_noisy_counts(
            2, self.bell, 512, profile, noise_seed=71, measurement_seed=81
        )
        changed_noise = sample_noisy_counts(
            2, self.bell, 512, profile, noise_seed=72, measurement_seed=81
        )
        self.assertEqual(first, replay)
        self.assertNotEqual(first, changed_noise)
        self.assertEqual(sum(first.values()), 512)

    def test_single_qubit_full_depolarization_has_no_partial_results(self) -> None:
        operations = (Operation("X", (0,)), Operation("MEASURE_ALL", ()))
        counts = sample_noisy_counts(
            1, operations, 128, DepolarizingPauliNoise(1.0, 0.0),
            noise_seed=123, measurement_seed=456,
        )
        self.assertEqual(sum(counts.values()), 128)
        self.assertEqual(set(counts), {"0", "1"})

    def test_two_qubit_full_depolarization_matches_channel_support(self) -> None:
        operations = (Operation("CX", (0, 1)), Operation("MEASURE_ALL", ()))
        counts = sample_noisy_counts(
            2, operations, 15_000, DepolarizingPauliNoise(0.0, 1.0),
            noise_seed=1234, measurement_seed=5678,
        )
        self.assertEqual(set(counts), {"00", "01", "10", "11"})
        expected = {"00": 1 / 5, "01": 4 / 15, "10": 4 / 15, "11": 4 / 15}
        for outcome, probability in expected.items():
            with self.subTest(outcome=outcome):
                self.assertLess(abs(counts[outcome] / 15_000 - probability), 0.015)
        self.assertEqual(sum(counts.values()), 15_000)

    def test_fault_is_injected_before_selected_operation(self) -> None:
        with self.assertRaisesRegex(SimulationFault, "BEFORE_OPERATION_1") as raised:
            sample_noisy_counts(
                2, self.bell, 64, DepolarizingPauliNoise(0.1, 0.2),
                noise_seed=1, measurement_seed=2, fault_at_operation=1,
            )
        self.assertEqual(raised.exception.operation_index, 1)

    def test_invalid_noise_probabilities_and_work_bounds_reject(self) -> None:
        for value in (-0.1, 1.1, math.nan, math.inf, True):
            with self.subTest(value=value):
                with self.assertRaises(ContractError):
                    DepolarizingPauliNoise(value, 0.0)
        with self.assertRaisesRegex(ContractError, "unsigned 64-bit"):
            sample_noisy_counts(
                2, self.bell, 1, DepolarizingPauliNoise(0.0, 0.0),
                noise_seed=-1, measurement_seed=2,
            )
        with self.assertRaisesRegex(ContractError, "100000"):
            sample_noisy_counts(
                2, self.bell, 100_001, DepolarizingPauliNoise(0.0, 0.0),
                noise_seed=1, measurement_seed=2,
            )
        with self.assertRaisesRegex(ContractError, "amplitude-update bound"):
            sample_noisy_counts(
                12, self.bell, 100_000, DepolarizingPauliNoise(0.0, 0.0),
                noise_seed=1, measurement_seed=2,
            )

    def test_invalid_measurement_grammar_and_target_reject(self) -> None:
        with self.assertRaisesRegex(ContractError, "end with MEASURE_ALL"):
            sample_noisy_counts(
                2, self.bell[:-1], 4, DepolarizingPauliNoise(0.0, 0.0),
                noise_seed=1, measurement_seed=2,
            )
        invalid = (Operation("H", (2,)), Operation("MEASURE_ALL", ()))
        with self.assertRaisesRegex(ContractError, "outside the request"):
            sample_noisy_counts(
                2, invalid, 4, DepolarizingPauliNoise(0.0, 0.0),
                noise_seed=1, measurement_seed=2,
            )


if __name__ == "__main__":
    unittest.main()
