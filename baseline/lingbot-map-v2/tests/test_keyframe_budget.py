import unittest

from lingbot_map2.utils.load_fn import quarter_keyframe_ids


class KeyframeBudgetTest(unittest.TestCase):
    def test_default_budget_counts_initialization(self):
        for frames, expected in (
            (8, 8), (31, 8), (32, 8), (35, 8), (36, 9),
            (271, 67), (320, 80), (321, 80), (1279, 319), (1280, 320), (2000, 320),
        ):
            with self.subTest(frames=frames):
                keys = quarter_keyframe_ids(frames)
                self.assertEqual(len(keys), expected)
                self.assertEqual(keys[:8], list(range(8)))
                self.assertEqual(keys, sorted(set(keys)))
                if expected > 8:
                    self.assertEqual(keys[-1], frames - 1)

    def test_explicit_requests_include_prefix_in_budget(self):
        self.assertEqual(len(quarter_keyframe_ids(48, num_keyframes=12)), 12)
        self.assertEqual(quarter_keyframe_ids(48, interval=10), [*range(8), 8, 18, 28, 38])
        for options in ({"num_keyframes": 13}, {"interval": 4}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                quarter_keyframe_ids(48, **options)
        with self.assertRaises(ValueError):
            quarter_keyframe_ids(7)
