from dataclasses import asdict, replace
from pathlib import Path
import unittest

import numpy as np

from modmagic.audio import FPS
from modmagic.convert import Prepared, Result, SampleSettings, prepare, render_result
from modmagic.flex_trace import FORMAT, bytes_for_codes, decode_blocks
from modmagic.module import Module, Sample, Timeline, Voice
from modmagic.presets import scope96
from modmagic.section_trace import SectionBook
from modmagic.slack_quality import quality_upgrades
from modmagic.z_encoder import _books, _pages, _seed_bank, _with_pages
from modmagic.z_export import CartridgeBuilder


def fixture(values, slack, *, frames=12):
    settings = scope96()
    path = Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod'
    source = Sample('instrument', np.asarray(values, np.int16), 64, 0, len(values), len(values))
    blank = Sample('spare', np.zeros(0, np.int16), 64, 0, 0, 0)
    mod = Module(path, 'test', [source] + [blank]*30, [0], [])
    options = [SampleSettings(bits=4) for _ in mod.samples]
    bank = [prepare(blank, options[0])] + [prepare(s, o) for s, o in zip(mod.samples, options)]
    voices = {ch: (0, 0, 1, 0, 0) for ch in range(4)}
    voices[0] = (1, 16, 1, 44771, 0)
    events = [(0, voices)]
    tl = Timeline([(0., (Voice(1,1000,64,1), Voice(), Voice(), Voice()))], [], frames/FPS, [], [])
    base = Result(bytes(32768), bank, events, frames,
                  dict(used_bytes=32768-slack, settings=asdict(settings), samples_per_frame=262), options)
    return mod, tl, settings, base


class SlackQualityTests(unittest.TestCase):
    def test_one_byte_precision_upgrade_and_protected_options(self):
        mod, tl, settings, base = fixture([23, -33, 79], 1)
        trial = next(p for p in quality_upgrades(mod, settings, base) if p.kind == 'restore sample precision')
        self.assertEqual(trial.estimated_saving, -1)
        np.testing.assert_array_equal(trial.prepared[1].pcm, mod.samples[0].pcm)
        builder = CartridgeBuilder(mod, tl, settings, compact=True)
        result = builder.build_events(trial.prepared, trial.options, trial.events, base.frames)
        np.testing.assert_array_equal(result.prepared[1].pcm, mod.samples[0].pcm)
        for guard in ('locked', 'mute', 'force_codec', 'trace_reuse'):
            options = base.sample_settings.copy()
            options[0] = replace(options[0], **{guard: True})
            self.assertEqual(list(quality_upgrades(mod, settings, replace(base, sample_settings=options))), [])
        self.assertEqual(list(quality_upgrades(mod, settings, replace(base, report={**base.report, 'used_bytes':32768}))), [])

    def test_partial_attack_uses_spare_and_returns_to_fractional_phase_in_actual_rom(self):
        values = np.random.default_rng(8).integers(-111, 111, 2300, dtype=np.int16)
        mod, tl, settings, base = fixture(values, 230)
        # A silent but live voice occupies #2. Slot #3 is a protected empty sample.
        base.events[0][1][1] = (2, 0, 1, 0, 0)
        base.sample_settings[2] = replace(base.sample_settings[2], locked=True)
        base.events[0][1][0] = (1, 16, 1, 44771, 5 << 16)
        builder = CartridgeBuilder(mod, tl, settings, compact=True)
        proposal = next(p for p in quality_upgrades(mod, settings, base) if p.kind == 'restore attack')
        self.assertEqual(dict(proposal.events)[0][0][0], 4)
        self.assertEqual(proposal.prepared[4].divide, base.prepared[1].divide)
        self.assertIs(proposal.prepared[1], base.prepared[1])
        self.assertEqual(dict(proposal.events)[1][0], (1, 16, 0, 44771, 0))
        before = builder.build_events(base.prepared, base.sample_settings, base.events, base.frames)
        after = builder.build_events(proposal.prepared, proposal.options, proposal.events, base.frames)
        self.assertGreater(after.report['used_bytes'], before.report['used_bytes'])
        restored = base.prepared.copy()
        restored[1] = prepare(mod.samples[0], replace(base.sample_settings[0], bits=8))
        target = render_result(replace(base, prepared=restored), raw_mix=True)
        original = render_result(before, raw_mix=True)
        candidate = render_result(after, raw_mix=True)
        self.assertTrue(np.any(target[:262] != original[:262]))
        np.testing.assert_array_equal(candidate[:262], target[:262])
        np.testing.assert_array_equal(candidate[262:], original[262:])

    def test_directory_literal_upgrade_can_replace_only_a_short_final_page(self):
        n = 768+9
        bank = _seed_bank(np.random.default_rng(18).integers(-85, 86, 2048, dtype=np.int16))
        book = _books(bank)[48]
        codes = 5*np.arange((n+47)//48, dtype=np.uint32)
        wave = decode_blocks(book, codes).ravel()[:n].copy()
        current = Prepared(wave, bytes_for_codes(book.geometry, codes), n, FORMAT, 1, SectionBook(bank, 48))
        current = _with_pages(current, _pages(current), retain_fixed=False)
        source = wave.copy()
        source[-9:] = [13, -42, 72, -3, 14, 93, 25, -19, -56]
        mod, _, settings, base = fixture(source, 6)
        base.prepared[1] = current
        proposal = next(p for p in quality_upgrades(mod, settings, base)
                        if p.kind == 'restore Trace pages' and -p.estimated_saving == 6)
        packet = proposal.prepared[1]
        self.assertEqual(_pages(packet)[0], _pages(current)[0])
        self.assertEqual(_pages(packet)[1][0], 7)
        np.testing.assert_array_equal(_with_pages(packet, _pages(packet)).pcm, source)

    def test_native_dictionary_spends_sixteen_bytes_and_preserves_codec_and_controls(self):
        rng = np.random.default_rng(53)
        shapes = rng.integers(-80, 81, (16, 16), dtype=np.int8)
        ids = np.arange(32, dtype='<u2') % 16
        baseline = shapes[ids].ravel().astype(np.int16)
        target = baseline.copy()
        target[16:32] += 5
        target[80:96] -= 4
        data = shapes.tobytes() + (16*ids).astype('<u2').tobytes()
        mod, tl, settings, base = fixture(target, 16)
        base.prepared[1] = Prepared(baseline, data, len(target), 256, 1)
        base.sample_settings[0] = SampleSettings(bits=8, codec='native', quality_db=12)
        choices = list(quality_upgrades(mod, settings, base))
        self.assertTrue(choices)
        for trial in choices:
            self.assertEqual(trial.kind, 'restore dictionary blocks')
            self.assertIs(trial.options[0], base.sample_settings[0])
            self.assertIs(trial.events, base.events)
            self.assertEqual(trial.estimated_saving, -16)
            builder = CartridgeBuilder(mod, tl, settings, compact=True)
            result = builder.build_events(trial.prepared, trial.options, trial.events, base.frames)
            self.assertEqual(result.prepared[1].bits, 272)
            self.assertLess(np.linalg.norm(target-result.prepared[1].pcm), np.linalg.norm(target-baseline))
        base.sample_settings[0] = replace(base.sample_settings[0], locked=True)
        self.assertFalse(list(quality_upgrades(mod, settings, base)))
