"""Instruction-level schedule checks; callback costs are explicit assumptions."""
import unittest
from modmagic.kernel_fast import (kernel, verify_timing, callback_limits,
                                  CRITICAL_SAMPLES, DISPLAY_START, DISPLAY_ROWS)


class FastKernelTests(unittest.TestCase):
    def test_all_uniform_delays_through_nine_cycles(self):
        self.assertLessEqual(len(kernel()), 0x400)
        for delay in range(10):
            result = verify_timing(delay)
            self.assertEqual(result['dac_interval_cycles'], 76)
            self.assertEqual(result['audio_writes'], 262)
            self.assertEqual(result['visible_rows'], 192)

    def test_per_site_latency_bounds_and_variable_delays(self):
        def bound(site, call):
            return 9 if site == 'display_arm_0' else 11 if site == 'display_arm_7' else 14
        verify_timing(bound)
        for seed in range(7):
            verify_timing(lambda site, call: (call * 7 + seed) %
                          (10 if site == 'display_arm_0' else 12 if site == 'display_arm_7' else 15))
        limits = callback_limits()
        self.assertEqual(len(limits), 262)
        self.assertEqual([i for i, limit in enumerate(limits) if limit == 9], list(CRITICAL_SAMPLES))
        self.assertEqual(CRITICAL_SAMPLES, tuple(range(DISPLAY_START, DISPLAY_START + DISPLAY_ROWS, 8)))

    def test_callback_deadline_is_enforced(self):
        with self.assertRaises(AssertionError):
            verify_timing(lambda site, call: 10 if site == 'display_arm_0' else 0)
        with self.assertRaises(AssertionError):
            verify_timing(lambda site, call: 15 if site in ('display_arm_1', 'display_arm_2') else 0)
        with self.assertRaises(AssertionError):
            verify_timing(lambda site, call: 12 if site == 'display_arm_7' else 0)


if __name__ == '__main__':
    unittest.main()
