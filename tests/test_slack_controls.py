from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from modmagic.convert import Prepared, Result, SampleSettings, render_result
from modmagic.dac import DUAL
from modmagic.progress import Cancelled
from modmagic.slack_controls import control_upgrades
from modmagic.z_render import make_renderer


class GainUpgradeTests(unittest.TestCase):
    def setUp(self):
        wave = np.tile(np.array([64,-64], dtype=np.int16), 20)
        tone = Prepared(wave, wave.astype(np.int8).tobytes(), 0, 8, 1)
        blank = Prepared(np.zeros(1, np.int16), b'\x00', 1, 8, 1)
        options = [SampleSettings(bits=8) for _ in range(3)]
        options[2] = replace(options[2], locked=True)
        initial = {ch:(0,0,1,0,0) for ch in range(4)}
        initial[0] = (2,12,1,65536,3<<16)
        self.base = Result(bytes(32768), [blank,tone,tone,tone], [(0,initial)], 16,
                           dict(samples_per_frame=262, settings=dict(dual_volume=True,output_dither=True),
                                filter_events=[(0, False)], joint_event_schedule=1), options)
        # The same packet supplies two original instruments. Only the first
        # can change. This gain error lies entirely inside a held note.
        perfect = replace(self.base, events=self.base.events+[(3,{0:(2,16,0,65536,0)}),
                                                               (7,{0:(2,12,0,65536,0)})])
        self.original = DUAL.pcm8(render_result(perfect), validate=True)
        self.played = DUAL.pcm8(render_result(self.base), validate=True)
        self.evaluate = SimpleNamespace(
            original=self.original, pcm8=lambda _: self.played, render=make_renderer(),
            _original_owners={0:{0:1}, 8:{0:3}},
            presence_groups=lambda: {1: [(0,8*262)], 3: [(8*262,16*262)]},
            presence_details=lambda _: {1:.4, 3:.01})

    def test_gain_proposals_improve_real_pcm_and_restore_the_held_voice(self):
        previous = np.sum((self.original.astype(float)-self.played)**2)
        improvements = []
        for proposal in control_upgrades(self.base, self.evaluate):
            self.assertEqual(proposal.instruments, (1,))
            rows = dict(proposal.events)
            self.assertEqual(rows[0][0][2:], self.base.events[0][1][0][2:])
            for frame, changes in proposal.events[1:]:
                self.assertEqual(changes[0][2:], (0,65536,0))
                self.assertLessEqual(frame, 8)
            remixed = DUAL.pcm8(render_result(replace(self.base, events=proposal.events)),validate=True)
            np.testing.assert_array_equal(remixed[8*262:], self.played[8*262:])
            improvements.append(previous - np.sum((self.original.astype(float)-remixed)**2))
        self.assertTrue(improvements)
        self.assertGreater(max(improvements), 0)

    def test_gain_change_requires_editable_packet_and_original_owner(self):
        for idx, field in ((1,'locked'), (0,'locked'), (1,'mute'), (0,'mute')):
            with self.subTest(slot=idx+1, field=field):
                opts = self.base.sample_settings.copy()
                opts[idx] = replace(opts[idx], **{field:True})
                self.assertFalse(list(control_upgrades(replace(self.base,sample_settings=opts), self.evaluate)))
        self.evaluate._original_owners = None
        self.assertFalse(list(control_upgrades(self.base, self.evaluate)))

    def test_control_search_checks_for_cancellation(self):
        def cancel(_, message):
            if 'around frame' in message:
                raise Cancelled()
        with self.assertRaises(Cancelled):
            list(control_upgrades(self.base, self.evaluate, progress=cancel))
