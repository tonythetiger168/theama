# SPDX-License-Identifier: Apache-2.0
import copy
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import world_physics_bench as b


class BenchmarkTests(unittest.TestCase):
    def test_sizes_and_distribution(self):
        self.assertEqual(len(b.cases(100)), 100)
        self.assertEqual(Counter(r["family"] for r in b.cases(800)),
                         {k:v[0] for k,v in b.FAMILIES.items()})
        self.assertEqual(len({r["case_id"] for r in b.cases(800)}), 800)

    def test_core_subset_and_determinism(self):
        full = {r["case_id"]:r for r in b.cases(800)}
        self.assertTrue(all(full[r["case_id"]] == r for r in b.cases(100)))
        self.assertEqual(b.cases(800), b.cases(800))

    def test_pairs_and_scene_isolation(self):
        groups = defaultdict(list)
        for r in b.cases(800):
            groups[r["scene_id"]].append(r)
        self.assertEqual(len(groups), 400)
        for pair in groups.values():
            self.assertEqual(len(pair), 2)
            self.assertEqual({r["expected"] for r in pair}, {"pass","fail"})
            self.assertEqual(len({r["split"] for r in pair}), 1)

    def test_all_oracle_cases(self):
        for r in b.cases(800):
            with self.subTest(case=r["case_id"]):
                idx = int(r["scene_id"].rsplit("-",1)[1])
                self.assertEqual(b.oracle(r["family"], r["observation"], b.fixture_approvals(idx)), r["expected"])

    def test_unknown_and_invalid(self):
        for family in b.FAMILIES:
            self.assertEqual(b.oracle(family, {}), "unknown")
        for x in (float("nan"), float("inf"), True, "1"):
            obs = b.observation("road", 1, True)
            obs["camera_dx"] = x
            self.assertEqual(b.oracle("road", obs), "unknown")
        obs = b.observation("road", 1, True)
        obs["calibrated"] = False
        self.assertEqual(b.oracle("road", obs), "unknown")

    def test_camera_confounds(self):
        for i in range(1, 50, 2):
            for good in (True,False):
                obs = b.observation("road", i, good)
                expected = b.oracle("road", obs)
                obs["camera_dx"] += 1000
                obs["observed_dx"] += 1000
                self.assertEqual(b.oracle("road", obs), expected)

    def test_exception_scope(self):
        obs = b.observation("fantasy", 3, True)
        self.assertEqual(b.oracle("fantasy", obs), "fail")
        self.assertEqual(b.oracle("fantasy", obs, b.fixture_approvals(3)), "pass")
        for key in ("actor", "shot", "action", "rule"):
            other = dict(obs, **{key:"other"})
            self.assertEqual(b.oracle("fantasy", other, b.fixture_approvals(3)), "fail")

    def test_evaluation_only_rights(self):
        for row in b.cases(800):
            self.assertTrue(row["evaluation_only"])
            self.assertFalse(row["training_allowed"])
            with self.assertRaises(ValueError):
                b.validate_training_intake(row)
        # Merely changing flags does not grant rights.
        row = dict(b.cases(100)[0], evaluation_only=False, training_allowed=True)
        with self.assertRaises(ValueError):
            b.validate_training_intake(row)
        with self.assertRaises(ValueError):
            b.validate_training_intake({"evaluation_only":False, "training_allowed":True})

    def test_fixture_hash_integrity(self):
        for row in b.cases(800):
            self.assertEqual(row["fixture_sha256"], b.digest(row["observation"]))
        row = copy.deepcopy(b.cases(100)[0])
        row["observation"]["com"] = 123
        self.assertNotEqual(row["fixture_sha256"], b.digest(row["observation"]))

    def test_score_abstention_and_balanced_accuracy(self):
        rows = b.cases(800)
        correct = {r["case_id"]:r["expected"] for r in rows}
        perfect = b.score_predictions(rows, correct)
        self.assertEqual(perfect["total"], 640)
        self.assertEqual(perfect["macro_accuracy"], 1)
        self.assertEqual(perfect["coverage"], 1)
        empty = b.score_predictions(rows, {})
        self.assertEqual(empty["macro_accuracy"], 0)
        self.assertEqual(empty["coverage"], 0)
        self.assertIsNone(empty["conditional_accuracy"])
        self.assertEqual(b.score_predictions(rows, {r["case_id"]:"pass" for r in rows})["macro_accuracy"], 0.5)
        with self.assertRaises(ValueError):
            b.score_predictions(rows, {"unknown-id":"pass"})
        with self.assertRaises(ValueError):
            b.score_predictions(rows, {rows[2]["case_id"]:"invalid"})

    def test_score_rejects_invalid_fixture_labels_and_duplicate_ids(self):
        rows = b.cases(100)
        with self.assertRaisesRegex(ValueError, "duplicate fixture IDs"):
            b.score_predictions(rows + [rows[2]], {})
        invalid = copy.deepcopy(rows)
        invalid[2]["expected"] = "unknown"
        with self.assertRaisesRegex(ValueError, "invalid fixture label"):
            b.score_predictions(invalid, {})

    def test_score_validates_predictions_outside_selected_split(self):
        rows = b.cases(100)
        calibration = next(r for r in rows if r["split"] == "calibration")
        with self.assertRaisesRegex(ValueError, "invalid prediction"):
            b.score_predictions(rows, {calibration["case_id"]: "bogus"}, "heldout")

    def test_road_environment_and_all_rules(self):
        self.assertEqual({r["rule_id"] for r in b.cases(100)}, b.RULES)
        obs = b.observation("road", 0, True)
        self.assertEqual(b.oracle("road", obs), "pass")
        obs["grade"] = 0.7
        self.assertEqual(b.oracle("road", obs), "fail")

    def test_contract(self):
        contract = {"version":b.VERSION, "ruleIds":sorted(b.RULES), "review":{
            "windowMs":1000, "unknownBlocks":True, "requireAssetSha256":True}}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"contract.json"
            p.write_text(json.dumps(contract))
            self.assertEqual(len(b.check_contract(p)),64)
            contract["review"]["unknownBlocks"] = False
            p.write_text(json.dumps(contract))
            with self.assertRaises(ValueError):
                b.check_contract(p)


if __name__ == "__main__":
    unittest.main()
