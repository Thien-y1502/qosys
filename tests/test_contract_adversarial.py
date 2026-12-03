import unittest
from unittest.mock import patch

from test_vqpu import bell_request
from qosys_vqpu.contract import ContractError, ExecutionRequest
from qosys_vqpu.simulator import sample_counts


class ContractAdversarialTests(unittest.TestCase):
    def test_no_numeric_coercion(self):
        for key in ("qubits", "shots", "seed"):
            for value in (True, 2.5, "2", None):
                with self.subTest(key=key, value=value):
                    request = bell_request()
                    request[key] = value
                    with self.assertRaises(ContractError):
                        ExecutionRequest.from_dict(request)

    def test_mid_measurement_rejected(self):
        request = bell_request()
        request["program"].insert(1, {"gate": "MEASURE_ALL", "targets": []})
        with self.assertRaisesRegex(ContractError, "mid-circuit"):
            ExecutionRequest.from_dict(request)

    def test_unknown_requirement_rejected(self):
        request = bell_request()
        request["requirements"]["max_error"] = 0.01
        with self.assertRaises(ContractError):
            ExecutionRequest.from_dict(request)

    def test_zero_probability_never_sampled_at_zero_draw(self):
        with patch("random.Random.random", return_value=0.0):
            self.assertEqual(sample_counts([0j, 1+0j], 1, 5, 1), {"1": 5})

    def test_malformed_containers(self):
        for key, value in (("program", {}), ("requirements", []), ("physical_qpu", "false")):
            request = bell_request()
            if key == "physical_qpu":
                request["requirements"][key] = value
            else:
                request[key] = value
            with self.subTest(key=key), self.assertRaises(ContractError):
                ExecutionRequest.from_dict(request)
