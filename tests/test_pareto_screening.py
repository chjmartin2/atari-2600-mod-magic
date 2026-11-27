import hashlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from modmagic.audio import FPS
from modmagic.convert import Settings
from modmagic.module import Sample, Timeline, Voice
from modmagic.pareto_search import ParetoSearch
from modmagic.pareto_view import ParetoView, _replay_events
from modmagic.song_snr import SongReference
from modmagic.z_context import ZRenderScorer


class Scorer:
    """Use real waveform/spectrum measurements; count or veto expensive checks explicitly."""
    def __init__(self):
        self.original = np.zeros(8192, dtype=np.int8)
        self.rate = 15734.26
        self.on_measurement = None
        self.calls = []
        self.guard = True

    def presence_groups(self):
        return {1: [(0, 4096)]}

    def pcm8(self, result):
        return result.pcm

    def preserves(self, before, after):
        return self.guard

    def __call__(self, result, stage, instruments=()):
        self.calls.append((result.report['rom_sha256'], instruments))
        spans = ((0, len(self.original)),)
        self.on_measurement(result, stage, instruments, result.pcm, result.z, spans)
        return result.z


def cartridge(name, amplitude, z, size=31000):
    return SimpleNamespace(report=dict(rom_sha256=name, used_bytes=size),
                           pcm=np.full(8192, amplitude, dtype=np.int8), z=z)


class CheapFirstTests(unittest.TestCase):
    def setUp(self):
        self.evaluate = Scorer()
        self.events = []
        with patch.dict(os.environ, MODMAGIC_PARETO_BACKEND='cpu'):
            self.search = ParetoSearch(self.evaluate, self.events.append)
        self.addCleanup(self.search.close)
        self.evaluate.on_measurement = self.search.record
        self.seed = cartridge('seed', 32, .2)
        self.evaluate(self.seed, 'seed')
        self.search.promote(self.seed)

    def consider(self, candidate, incumbent=None, **options):
        incumbent = self.seed if incumbent is None else incumbent
        edge = dict(parent=incumbent.report['rom_sha256'], child=candidate.report['rom_sha256'],
                    axis=0, edit='replacement', instrument=1)
        return self.search.consider(candidate, incumbent, self.evaluate, edge=edge, stage='trial', **options)

    def test_rejected_cheap_parent_is_not_assigned_a_z_or_published_as_a_5d_point(self):
        worse = cartridge('bad', 40, .01)
        self.assertIs(self.consider(worse), self.seed)
        self.assertEqual(self.evaluate.calls, [('seed', ())])
        info = self.search.summary(self.seed)
        self.assertEqual([r['id'] for r in info['points']], ['seed'])
        row, = info['screened']
        self.assertNotIn('z', row)
        self.assertEqual(len(row['errors4']), 4)
        self.assertEqual(row['decision'], 'four-axis veto')
        self.assertIs(self.search._partial_parents['bad'][1], worse)
        self.assertEqual(info['screening']['whole_z_skipped'], 1)
        self.assertIs(self.search.selected_result, self.seed)
        replay = ParetoView(None)
        for receipt in _replay_events(info):
            replay.update_state(receipt)
        self.assertEqual((replay.screened_count, replay.skipped_z), (1, 1))
        self.assertEqual(list(replay.scopes['song'].points), ['seed'])
        self.assertEqual(replay.scopes['song'].incumbent, 'seed')
        replay.update_state(info)
        self.assertEqual(replay.screened_count, 1)

    def test_four_pass_z_and_presence_still_decide_and_identical_smaller_reuses_score(self):
        z_loss = cartridge('less noise', 20, .3)
        self.assertIs(self.consider(z_loss), self.seed)
        better = cartridge('nearer', 15, .1)
        self.evaluate.guard = False
        self.assertIs(self.consider(better), self.seed)
        self.assertEqual(self.search.screened[-1]['decision'], 'presence veto')
        self.evaluate.guard = True
        self.assertIs(self.consider(better), better)
        self.assertIs(self.search.selected_result, better)
        self.assertEqual(self.evaluate.calls, [('seed', ()), ('less noise', ()), ('nearer', ())])
        same = cartridge('exact compact', 15, .1, size=30000)
        self.evaluate.guard = False
        self.assertIs(self.consider(same, better), same)
        self.assertEqual(self.search.screened[-1]['decision'], 'identical playback, smaller ROM')
        self.assertEqual(self.search.screened[-1]['z_source'], 'cached')
        self.assertEqual(self.search.song_rows['exact compact'], self.search.song_rows['nearer'])
        self.assertEqual(self.search.selected_result.report['used_bytes'], 30000)

    def test_exploration_probe_gets_an_actual_z_and_fast_scores_match_full_scores(self):
        tradeoff = cartridge('probe', 45, .02)
        self.assertIs(self.consider(tradeoff, explore_z=True), self.seed)
        row = self.search.screened[-1]
        self.assertEqual((row['decision'], row['z'], row['z_source']), ('four-axis veto', .02, 'scored'))
        self.assertEqual(self.search.song_rows['probe'], (*row['errors4'], row['z']))
        self.assertEqual(len(self.search.edges), 1)

    def test_joint_comparison_keeps_each_affected_instruments_mixed_cues(self):
        better = cartridge('better mix, lost phrase', 12, .1)
        values = {'seed': {1: .35, 4: .1}, 'better mix, lost phrase': {1: .08, 4: .11}}
        self.evaluate.presence_details = lambda result, ids: {i: values[result.report['rom_sha256']][i] for i in ids}
        self.evaluate.presence_accepts = lambda after, before: after <= before + 1e-9
        self.assertIs(self.consider(better, affected_cues=(1, 4)), self.seed)
        self.assertEqual(self.search.screened[-1]['decision'], 'presence veto')
        self.assertEqual(self.search.screened[-1]['worsened_instrument_cues'], [4])
        self.assertIs(self.consider(better, affected_cues=(1,)), better)

    def test_next_pareto_edit_of_split_tail_guards_each_original_owner(self):
        samples = [Sample(str(sid), np.arange(32, dtype=np.int8), 64, 0, 0, 32) for sid in range(1,8)]
        def voices(sid):
            return Voice(sid, 4000, 64, sid), Voice(5, 3000, 48, 1), Voice(), Voice()
        timeline = Timeline([(0, voices(1)), (2/FPS, voices(4))], [], 4/FPS, [], [])
        settings = Settings(auto_fit=False)
        ref = SongReference(SimpleNamespace(samples=samples), timeline, settings)
        context = ZRenderScorer(ref, timeline, settings)
        self.addCleanup(context.close)
        self.evaluate.rewrite_cue_owners = context.rewrite_cue_owners
        # Channel zero switches to the borrowed tail during instrument #1 and
        # continues reading it after the tracker changes its owner to #4.
        events = [(0, {0:(1,16,1,5000,0), 1:(5,12,1,3000,0)}), (1, {0:(7,16,1,5000,0)})]
        bank = [SimpleNamespace(loop_start=0, pcm=np.array([0,8])) for _ in range(8)]
        better = cartridge('less mix error, lost borrowed tail', 12, .1)
        for result in (self.seed, better):
            result.report['joint_event_schedule'] = 1
            result.events, result.prepared, result.sample_settings = events.copy(), bank.copy(), [None]*7
        better.prepared[7] = SimpleNamespace(loop_start=0, pcm=np.array([0,4]))
        self.assertEqual(context.rewrite_cue_owners(self.seed, better, (7,)), {1,4})
        losses = {1:.08, 4:.11, 5:.1}
        self.evaluate.presence_details = lambda result, ids: {i:(losses[i] if result is better else .1) for i in ids}
        self.evaluate.presence_accepts = context.presence_accepts
        self.assertIs(self.consider(better, instruments=(7,)), self.seed)
        self.assertEqual(self.search.screened[-1]['worsened_instrument_cues'], [4])
        self.assertIs(self.consider(better, affected_cues=(1,)), self.seed)
        better.events = events[:1]
        self.assertEqual(context.rewrite_cue_owners(self.seed, better, (7,)), {1,4,5})

    def test_cached_complete_local_dtw_needs_no_extra_call(self):
        tradeoff = cartridge('local full length', 40, .04)
        cached_digest = hashlib.sha256(tradeoff.pcm).digest()
        self.evaluate.cached_whole_z = lambda digest: .04 if digest == cached_digest else None
        self.assertIs(self.consider(tradeoff), self.seed)
        self.assertEqual(self.search.song_rows['local full length'][-1], .04)
        self.assertEqual(self.evaluate.calls, [('seed', ())])
        self.assertEqual(self.search.screened[-1]['z_source'], 'cached')
