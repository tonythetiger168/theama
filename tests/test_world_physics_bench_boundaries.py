# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import world_physics_bench as b


class BenchmarkBoundaryTests(unittest.TestCase):
    def test_overflow_abstains(self):
        cases = {
            "flight": {"mass": 1e308, "gravity": 10., "lift": 1e308, "mode": "hover"},
            "collision": {"center_a": -1e308, "center_b": 1e308, "radius_a": 1.7e308, "radius_b": 1.7e308},
            "road": {"mode": "vehicle", "calibrated": True, "camera_dx": -1e308,
                     "observed_dx": 1e308, "heading": 1, "gear": "D"},
        }
        for family, obs in cases.items():
            with self.subTest(family=family):
                self.assertEqual(b.oracle(family, obs), "unknown")

    def test_empty_time_interval_abstains(self):
        self.assertEqual(b.oracle("long-shot", {"timestamps_ms": [0],
                         "actor_ids": ["actor"], "duration_ms": 0}), "unknown")

    def test_full_fixture_regression(self):
        rows = b.cases(800)
        self.assertEqual(len(rows), 800)
        for row in rows:
            with self.subTest(case=row["case_id"]):
                index = int(row["scene_id"].rsplit("-", 1)[1])
                self.assertEqual(b.oracle(row["family"], row["observation"],
                                 b.fixture_approvals(index)), row["expected"])
                with self.assertRaises(ValueError):
                    b.validate_training_intake(row)


if __name__ == "__main__":
    unittest.main()
