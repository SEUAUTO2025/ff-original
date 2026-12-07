"""CPU checks for causal keyframe selection and its lifetime write budget."""

import unittest

from policy import OnlineKeyframes


ARMS = ("fixed", "flow", "geometry")


def run_policy(arm, length, signal, **options):
    gate = OnlineKeyframes(arm, **options)
    actions = []
    for frame_id in range(length):
        actions.append(gate.step(frame_id, **signal(frame_id)))
    return actions, gate.writes


def strong(_):
    return dict(flow_p95=0.9, outside_fraction=0.8, unsupported_fraction=0.9)


def quiet(_):
    return dict(flow_p95=0.0, outside_fraction=0.0, unsupported_fraction=0.0)


class OnlineKeyframesTest(unittest.TestCase):
    def test_initialization_and_quarter_budget_at_every_prefix(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                actions, writes = run_policy(arm, 700, strong, window=4)
                self.assertEqual(actions[:8], [True] * 8)
                self.assertFalse(any(actions[8:35]))
                self.assertEqual(writes, sum(actions))
                count = 0
                for seen, write in enumerate(actions, start=1):
                    count += int(write)
                    self.assertLessEqual(count, max(8, seen // 4))

    def test_identical_prefix_when_the_stream_ends_or_continues(self):
        # The cut is inside a slot, so an end-of-stream flush would be visible.
        for arm in ARMS:
            with self.subTest(arm=arm):
                signal = lambda i: strong(i) if i % 15 in (4, 5, 6) else quiet(i)
                short, _ = run_policy(arm, 321, signal)
                for tail in (strong, quiet):
                    long, _ = run_policy(arm, 400, lambda i: signal(i) if i < 321 else tail(i))
                    self.assertEqual(short, long[:321])

    def test_equal_number_of_writes_in_complete_windows(self):
        start, window, windows = 35, 8, 10
        end = start + window * windows
        for arm in ARMS:
            with self.subTest(arm=arm):
                actions, writes = run_policy(arm, end, strong, window=window)
                self.assertEqual(writes, 8 + windows)
                for first in range(start, end, window):
                    slot = actions[first:first + window]
                    self.assertEqual(sum(slot), 1)
                    if arm == "fixed":
                        self.assertTrue(slot[-1])
                    else:
                        self.assertTrue(any(slot[:-1]))
                idle, _ = run_policy(arm, end, quiet, window=window)
                self.assertTrue(all(idle[first + window - 1] for first in range(start, end, window)))

    def test_cap_stops_new_writes_and_accepts_later_arrivals(self):
        for arm in ARMS:
            for cap in (8, 10, 320):
                with self.subTest(arm=arm, cap=cap):
                    actions, writes = run_policy(arm, 3200, strong, cap=cap, window=8)
                    self.assertEqual(len(actions), 3200)
                    self.assertEqual(sum(actions), cap)
                    self.assertEqual(writes, cap)
                    self.assertFalse(any(actions[-100:]))


if __name__ == "__main__":
    unittest.main()
