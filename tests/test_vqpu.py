from __future__ import annotations

import unittest

from qosys_vqpu.contract import ContractError
from qosys_vqpu.controller import VirtualQPUController


def bell_request(*, physical: bool = False) -> dict:
    return {
        "contract_version": "qosys.exec.v0",
        "request_id": "g2-bell-test",
        "backend": "vqpu.local",
        "qubits": 2,
        "shots": 1024,
        "seed": 20261012,
        "requirements": {"physical_qpu": physical},
        "program": [
            {"gate": "H", "targets": [0]},
            {"gate": "CX", "targets": [0, 1]},
            {"gate": "MEASURE_ALL", "targets": []},
        ],
    }


class VirtualQPUTest(unittest.TestCase):
    def test_bell_state(self) -> None:
        result = VirtualQPUController().execute(bell_request())
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(sum(result["counts"].values()), 1024)
        self.assertEqual(set(result["counts"]), {"00", "11"})
        self.assertAlmostEqual(result["exact_probabilities"]["00"], 0.5)
        self.assertAlmostEqual(result["exact_probabilities"]["11"], 0.5)
        self.assertFalse(result["metadata"]["physical_qpu_executed"])

    def test_deterministic_sampling(self) -> None:
        controller = VirtualQPUController()
        first = controller.execute(bell_request())["counts"]
        second = controller.execute(bell_request())["counts"]
        self.assertEqual(first, second)

    def test_refuses_physical_semantic_downgrade(self) -> None:
        with self.assertRaisesRegex(ContractError, "refusing semantic downgrade"):
            VirtualQPUController().execute(bell_request(physical=True))

    def test_rejects_unsupported_gate(self) -> None:
        request = bell_request()
        request["program"][0] = {"gate": "T", "targets": [0]}
        with self.assertRaisesRegex(ContractError, "unsupported gate"):
            VirtualQPUController().execute(request)

    def test_rejects_out_of_range_qubit(self) -> None:
        request = bell_request()
        request["program"][0] = {"gate": "H", "targets": [2]}
        with self.assertRaisesRegex(ContractError, "outside the request"):
            VirtualQPUController().execute(request)

    def test_rejects_wrong_backend(self) -> None:
        request = bell_request()
        request["backend"] = "unknown.backend"
        with self.assertRaisesRegex(ContractError, "unsupported backend"):
            VirtualQPUController().execute(request)

    def test_rejects_program_without_terminal_measurement(self) -> None:
        request = bell_request()
        request["program"] = request["program"][:-1]
        with self.assertRaisesRegex(ContractError, "must end with MEASURE_ALL"):
            VirtualQPUController().execute(request)


if __name__ == "__main__":
    unittest.main()
