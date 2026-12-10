import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vector_residency_validator.acceptance import resource_cap_gate, run_acceptance
from vector_residency_validator.scenario import run_realtime_convergence

ROOT = Path(__file__).resolve().parents[1]


class AcceptanceTests(unittest.TestCase):
    def test_resource_cap_gate_enforces_all_five_resource_classes(self):
        result = resource_cap_gate()
        self.assertTrue(result["passed"], result["checks"])
        self.assertTrue(all(result["checks"].values()))

    def test_realtime_wall_convergence_within_five_seconds(self):
        result = run_realtime_convergence()
        self.assertTrue(result["passed"], result)
        self.assertLessEqual(result["convergence_wall_elapsed_ms"], 5000)
        self.assertEqual(
            set(result["replica_generations"].values()),
            {result["expected_generation"]},
        )

    def test_quick_acceptance_report_passes_slo_thresholds(self):
        report = run_acceptance(quick=True, profile="fast", write_report=False)
        self.assertTrue(report["passed"], report["gates"])
        gates = report["gates"]
        self.assertGreaterEqual(gates["throughput_ratio"], 0.75)
        self.assertLessEqual(gates["p99_overhead_ratio"], 1.15)
        self.assertLessEqual(gates["convergence_max_elapsed_ms"], 5000)
        self.assertTrue(gates["naive_baseline_reproduces_failure"])

    def test_cli_check_writes_json_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vector_residency_validator",
                    "check",
                    "--quick",
                    "--profile",
                    "fast",
                    "--report-path",
                    str(report_path),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertIn("gates", data)


if __name__ == "__main__":
    unittest.main()
