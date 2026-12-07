import unittest
from pathlib import Path

from policy import CAPS, POLICIES, result_directory, select_keys


class KeyPolicyTest(unittest.TestCase):
    def test_budget_and_legacy_identity(self):
        for count in (8, 9, 31, 32, 35, 36, 271, 319, 320, 321, 640, 1201, 1279, 1280, 4071, 4661):
            original = select_keys(count, "legacy")
            for policy, (numerator, denominator) in CAPS.items():
                with self.subTest(count=count, policy=policy):
                    ids = select_keys(count, policy)
                    budget = 8 if count < 32 else min(320, count * numerator // denominator)
                    self.assertEqual(len(ids), min(len(original), budget))
                    self.assertEqual(ids[:8], list(range(8)))
                    self.assertEqual(ids, sorted(set(ids)))
                    self.assertTrue(set(ids).issubset(original))
                    if len(original) <= budget:
                        self.assertEqual(ids, original)
            if count <= 320:
                self.assertEqual(select_keys(count, "cap25"), select_keys(count, "quarter"))

    def test_boundaries_and_isolation(self):
        self.assertEqual([len(select_keys(271, p)) for p in POLICIES], [271, 67, 67, 90, 135, 203])
        self.assertEqual(len(select_keys(31, "legacy")), 31)
        for policy in POLICIES:
            with self.assertRaises(ValueError):
                select_keys(7, policy)
        with self.assertRaises(ValueError):
            select_keys(32, "incorrect")
        root = Path("/temporary/result")
        self.assertEqual(result_directory(root, "quarter"), root)
        self.assertEqual(len({result_directory(root, p) for p in POLICIES}), len(POLICIES))


if __name__ == "__main__":
    unittest.main()
