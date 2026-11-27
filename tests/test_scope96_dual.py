"""Cycle and binary compatibility checks for interleaved scope96 volume pairs."""
import hashlib
import unittest
from unittest.mock import patch

from modmagic.kernel_scope96 import assemble, callback_limits, kernel, verify_timing
from modmagic.kernel_fast import model_timing


class DualScope96Tests(unittest.TestCase):
    def test_single_volume_kernel_remains_identical(self):
        digest = hashlib.sha256(kernel()).hexdigest()
        self.assertEqual(digest,'2938cfbddccea9df66af6b320eb6cb5a7bed9001f936dce47b016f1e6e262aa0')

    def test_dual_volume_fetches_and_graphics_at_every_callback_deadline(self):
        limits = callback_limits(dual=True)
        single = callback_limits()
        self.assertEqual([bool(v) for v in limits],[bool(v) for v in single])
        self.assertGreaterEqual(min(v for v in limits if v),47)
        self.assertGreaterEqual(limits[38],53)
        self.assertGreaterEqual(limits[55],50)
        self.assertGreaterEqual(limits[208],50)
        budgets = [v for v in limits if v]
        for skew in (False,True):
            def latency(_,call):
                if not call:
                    return 30
                budget = budgets[(call-1)%len(budgets)]
                return call*17%(budget+1) if skew else budget

            self.assertEqual(verify_timing(latency,dual=True),
                             dict(scanlines=262,audio_writes=524,scope_rows=80,
                                  scope_points=96,callback_count=164))

    def test_one_cycle_early_graphics_overwrites_last_pixels_of_stream_three(self):
        code, labels = assemble(dual=True)
        aligned = bytes.fromhex('a9 03 a8 a9 04 aa a9 05 86 84 ea')
        early = bytes.fromhex('a9 03 85 82 a9 04 aa a9 05 a4 82')
        self.assertEqual(code.count(aligned), 2)
        with patch('modmagic.kernel_scope96.assemble', return_value=(code.replace(aligned, early), labels)):
            with self.assertRaises(AssertionError) as caught:
                verify_timing(dual=True)
        phase, row, stream, bit, writes = caught.exception.args[0]
        self.assertEqual((row, stream), (112, 3))
        self.assertEqual(bit, 7 if phase else 6)

    def test_uniform_stall_one_cycle_past_shortest_window_loses_cadence(self):
        shortest = min(v for v in callback_limits(dual=True) if v)
        self.assertEqual(verify_timing(shortest,dual=True)['scope_points'],96)
        with self.assertRaises(AssertionError):
            verify_timing(shortest+1,dual=True)

    def test_black_separators_and_vsync_after_moving_loop_bookkeeping(self):
        trace=model_timing(0,assembler=lambda:assemble(dual=True))
        sync=[(c,v) for c,r,v,_ in trace if r==0]
        start=sync[0][0]//76
        self.assertEqual(sync[1][0]-sync[0][0],3*76)
        colors={c//76:v for c,r,v,_ in trace if r==8}
        color=0
        for frame in range(2):
            for row in range(262):
                color=colors.get(start+262*frame+row,color)
                expected=7 if row in range(48,80,2) else 0
                self.assertEqual(color,expected)

