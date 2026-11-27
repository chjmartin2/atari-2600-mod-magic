"""The final verified cartridge owns the quality budget, including previously free bytes."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.audio import FPS
from modmagic.convert import Prepared, SampleSettings, prepare, schedule_voice_events
from modmagic.joint_optimize import finish_search
from modmagic.joint_rewrite import Rewrite
from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.pareto_search import ParetoSearch
from modmagic.presets import scope96
from modmagic.song_snr import SongReference
from modmagic.z_context import ZRenderScorer
from modmagic.z_export import CartridgeBuilder
from modmagic.z_render import make_renderer


class FinalQualitySpendTests(unittest.TestCase):
    def setUp(self):
        # The source fits the dual DAC levels exactly. Restoring the first
        # active instrument costs 96 physical bytes and the second costs 160.
        patterns = [np.tile([-64,64,96,-32,64,-96,-64,32], 24),
                    np.tile([64,-32,96,-64,-96,32,64,96], 40)]
        samples = [Sample(str(i), wave.astype(np.int8), 64, 0, 0, len(wave))
                   for i, wave in enumerate(patterns)]
        samples.extend(Sample('', np.array([], np.int8), 0, 0, 0, 0) for _ in range(29))
        path = Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod'
        self.song = Module(path, 'quality budget', samples, [0], [])
        self.settings = replace(scope96(), gain=4.)
        self.timeline = Timeline([(0., (Voice(1,2700,64,1), Voice(), Voice(), Voice())),
                                  (12/FPS, (Voice(2,4700,64,2), Voice(), Voice(), Voice()))],
                                 [], 24/FPS, [], [])
        self.build = CartridgeBuilder(self.song, self.timeline, self.settings)
        self.options = [SampleSettings(bits=4) for _ in samples]
        rng = np.random.default_rng(0)
        self.bank = [Prepared(np.zeros(1, np.int16), b'\x00', 1, 8, 1)]
        for sample, option in zip(samples, self.options):
            distorted = rng.integers(-32, 32, len(sample.pcm)).astype(np.int8)
            self.bank.append(prepare(replace(sample, pcm=distorted), option))
        self.events, self.frames = schedule_voice_events(self.timeline, self.bank, self.settings)
        self.scorer = ZRenderScorer(SongReference(self.song, self.timeline, self.settings),
                                    self.timeline, self.settings, render=make_renderer())
        self.addCleanup(self.scorer.close)
        self.search = ParetoSearch(self.scorer)
        self.addCleanup(self.search.close)
        self.scorer.on_measurement = self.search.record

    def seed(self, *, exact=False, space=None):
        bank, options = self.bank.copy(), self.options.copy()
        if exact:
            for sid in (1, 2):
                bank[sid] = prepare(self.song.samples[sid-1], options[sid-1])
        packed = self.build.build_events(bank, options, self.events, self.frames)
        if space is not None:
            # Reserve the rest with an immutable PCM packet. This tests the
            # actual cartridge layout and makes the final 256 bytes observable.
            length = packed.report['free_bytes'] - space
            wave = np.random.default_rng(12).integers(-128, 128, length, dtype=np.int16).astype(np.int8)
            options[2] = SampleSettings(bits=8, locked=True)
            bank[3] = prepare(Sample('reserved', wave, 0, 0, 0, 0), options[2])
            packed = self.build.build_events(bank, options, self.events, self.frames)
            self.assertEqual(packed.report['free_bytes'], space)
        return packed

    def full_precision(self, base, sid):
        bank, options = base.prepared.copy(), base.sample_settings.copy()
        options[sid-1] = SampleSettings(bits=8)
        bank[sid] = prepare(self.song.samples[sid-1], options[sid-1])
        return Rewrite(f'Restore {sid}', 'quality upgrade', (sid,), bank, base.events,
                       options, len(base.prepared[sid].packed)-len(bank[sid].packed), False)

    def finish(self, seed, upgrades, *, deadline=None, explore_winner=None):
        after_explore = []
        def explore(mod, settings, winner, *args):
            if explore_winner is not None:
                edge = dict(parent=winner.report['rom_sha256'], child=explore_winner.report['rom_sha256'],
                            axis=3, instrument=1, edit='compact equivalent audio')
                winner = self.search.consider(explore_winner, winner, self.scorer, edge=edge,
                                              stage='compact equivalent audio')
                self.assertIs(winner, explore_winner)
            after_explore.append(winner)
            return winner
        def provide(mod, settings, base, **kwargs):
            self.assertTrue(after_explore, 'The pass must examine the final search winner')
            return upgrades(base, kwargs['progress'])
        with ExitStack() as stack:
            for name in ('joint_proposals', 'baked_proposals', 'region_proposals'):
                stack.enter_context(patch(f'modmagic.joint_optimize.{name}', return_value=()))
            stack.enter_context(patch.object(self.search, 'explore', side_effect=explore))
            stack.enter_context(patch('modmagic.joint_optimize.quality_upgrades', side_effect=provide))
            stack.enter_context(patch('modmagic.joint_optimize.control_upgrades', return_value=()))
            return finish_search(self.song, self.timeline, self.settings, seed, self.build,
                                 self.scorer, self.search, deadline=deadline)

    def test_existing_space_is_spent_in_successive_verified_roms_until_full(self):
        seed = self.seed(space=256)
        room_seen = []
        def upgrades(base, _):
            room_seen.append(base.report['free_bytes'])
            sid = 1 if base.prepared[1].bits == 4 else 2
            yield self.full_precision(base, sid)

        result = self.finish(seed, upgrades)
        self.assertEqual(room_seen, [256, 160])
        self.assertEqual(result.report['used_bytes'], len(result.rom))
        np.testing.assert_array_equal(self.scorer.pcm8(result), self.scorer.original)
        spend = result.report['joint_search']['quality_spend']
        self.assertEqual((spend['initial_free_bytes'], spend['final_free_bytes']), (256, 0))
        self.assertEqual((spend['stop_reason'], len(spend['accepted'])), ('full', 2))

    def test_final_winner_can_create_spending_room_late(self):
        compact = self.seed(space=256)
        bank, options = compact.prepared.copy(), compact.sample_settings.copy()
        # The earlier search can find the same waveform in a smaller encoding.
        # The final pass must receive that particular winning packet and ROM.
        options[0] = SampleSettings(bits=8)
        points = bank[1].pcm
        bank[1] = Prepared(points, points.astype(np.int8).tobytes(), bank[1].loop_start, 8, 1)
        seed = self.build.build_events(bank, options, compact.events, compact.frames)
        self.assertEqual(seed.report['free_bytes'], 160)
        seen = []
        def proposals(base, _):
            seen.append(base.report['rom_sha256'])
            if base.prepared[1].bits == 4:
                yield self.full_precision(base, 1)
        result = self.finish(seed, proposals, explore_winner=compact)
        self.assertEqual(seen[0], compact.report['rom_sha256'])
        spend = result.report['joint_search']['quality_spend']
        self.assertEqual((spend['initial_free_bytes'], spend['final_free_bytes']), (256, 160))
        self.assertEqual(len(spend['accepted']), 1)

    def test_more_expensive_packet_with_identical_output_keeps_the_space(self):
        seed = self.seed(exact=True, space=256)
        result = self.finish(seed, lambda base, _: [self.full_precision(base, 1)])
        self.assertEqual(result.rom, seed.rom)
        spend = result.report['joint_search']['quality_spend']
        self.assertGreaterEqual(spend['packed_trials'], 1)
        self.assertEqual(spend['accepted'], [])
        self.assertEqual((spend['stop_reason'], spend['final_free_bytes']), ('no_verified_upgrade', 256))

    def test_deadline_between_upgrades_returns_the_verified_partial_spend(self):
        seed = self.seed(space=256)
        clock = [0.]
        def upgrades(base, progress):
            if base.prepared[1].bits == 8:
                clock[0] = 11.
                progress(None, 'Screening the next precision upgrade')
            yield self.full_precision(base, 1)
        with patch('modmagic.joint_optimize.time.monotonic', side_effect=lambda: clock[0]):
            result = self.finish(seed, upgrades, deadline=10.)
        self.assertEqual((result.prepared[1].bits, result.prepared[2].bits), (8, 4))
        self.assertEqual(result.report['used_bytes'], 32768-160)
        spend = result.report['joint_search']['quality_spend']
        self.assertEqual((spend['stop_reason'], len(spend['accepted'])), ('time_budget', 1))
        self.assertEqual(spend['final_free_bytes'], 160)
