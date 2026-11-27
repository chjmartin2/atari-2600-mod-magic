"""A rewritten cartridge must reopen with its real events and survive a bounded search."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest

from modmagic import module
from modmagic.convert import SampleSettings, convert, convert_optimized, pack_voice_events, save_result
from modmagic.led_filter import schedule
from modmagic.packed_events import canonical, decode
from modmagic.presets import scope96
from modmagic.progress import Cancelled
from modmagic.z_cartridge import read_cartridge
from modmagic.z_export import CartridgeBuilder
from modmagic.z_render import make_renderer
from modmagic.dac import volume_dac


class JointExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.song = module.read_mod(Path(module.__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod')
        cls.timeline = module.sequence(cls.song)
        cls.options = [SampleSettings(bits=8) for _ in cls.song.samples]

    def test_reopen_and_zero_budget_resume_keep_real_offsets_and_audio(self):
        for codec in ('legacy', 'channel-lz'):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as tmp:
                settings = replace(scope96(), end=.45, auto_fit=False, event_codec=codec)
                base = convert(self.song, self.timeline, settings, self.options)
                builder = CartridgeBuilder(self.song, self.timeline, settings, compact=True)
                rows = [(frame, dict(voices)) for frame, voices in base.events]
                for ch, (sid, gain, trigger, step, _) in rows[0][1].items():
                    if sid and len(base.prepared[sid].pcm) > 3:
                        rows[0][1][ch] = (sid, gain, 1, step, 3 << 16)
                        break
                self.assertNotEqual(rows, base.events)
                rewritten = builder.build_events(base.prepared, base.sample_settings, rows, base.frames)
                pcm = volume_dac(settings.dual_volume).pcm8(make_renderer()(rewritten), validate=True)
                rewritten.report['digital_pcm8_sha256'] = hashlib.sha256(pcm).hexdigest()
                path = Path(tmp) / 'song.bin'
                save_result(rewritten, path)
                loaded = read_cartridge(path, self.song, self.timeline, settings)
                self.assertEqual(loaded.events, canonical(rows))
                result = convert_optimized(self.song, self.timeline, settings, loaded.sample_settings,
                                           initial=loaded, search_seconds=0)
                self.assertEqual(result.rom, rewritten.rom)
                self.assertEqual(result.report['digital_pcm8_sha256'], rewritten.report['digital_pcm8_sha256'])
                self.assertTrue(result.report['joint_search']['budget_expired'])
                self.assertEqual(result.report['pareto_search']['selected'], rewritten.report['rom_sha256'])

    def test_legacy_dictionary_offsets_and_filter_only_frames(self):
        settings = replace(scope96(), event_codec='legacy')
        timeline = replace(self.timeline, filter_events=[(0., True), (.1, False)])
        frames = 450
        switches = schedule(timeline, settings, frames)
        changes = {0:{ch:(ch+1, 16, 1, 32768, 0) for ch in range(4)}}
        for f in range(1, 80):
            changes[f] = {ch:((ch+f)%4+1, 8+(f%2)*8, 1, 32768+(f%2)*4096, 0)
                          for ch in range(4)}
        changes[80] = {2:(3, 4, 1, 40000, 7<<16)}
        for f in switches:
            changes.setdefault(f, {})
        rows = sorted(changes.items())
        stream, _ = pack_voice_events(timeline, settings, rows, frames)
        self.assertTrue(int.from_bytes(stream[4:8], 'little') & 0x80000000)
        self.assertEqual(decode(stream), (canonical(rows), switches, frames))

    def test_user_stop_propagates_instead_of_publishing_a_timeout_fallback(self):
        settings = replace(scope96(), end=.35)
        seed = convert(self.song, self.timeline, settings, self.options)
        def stop(_, message):
            if 'Comparing instrument banks' in message:
                raise Cancelled()
        with self.assertRaises(Cancelled):
            convert_optimized(self.song, self.timeline, settings, seed.sample_settings,
                              initial=seed, progress=stop, search_seconds=1.)

    def test_quick_bank_resume_requires_a_completed_protected_refinement(self):
        settings = replace(scope96(), end=.35, trace_depth=0)
        base = convert(self.song, self.timeline, settings, self.options)
        def resume(seed):
            return convert_optimized(self.song, self.timeline, settings, seed.sample_settings,
                                     initial=seed, search_seconds=0)
        probed = resume(base)
        prior = dict(probed.report['z_optimization'], depth=1)
        for objective, refinement, reused in (
            ('zimtohrli-only', {'accepted': 0}, False),
            ('zimtohrli-presence', {}, False),
            ('zimtohrli-presence', {'accepted': 0}, True),
        ):
            with self.subTest(objective=objective, refinement=refinement):
                seed = replace(base, report=dict(base.report, encoder_objective=objective,
                                                 z_refinement=refinement, z_optimization=prior))
                audit = resume(seed).report['joint_search']
                self.assertEqual(audit['reused_bank'], reused)
                self.assertEqual(audit['bank_budget_expired'], not reused)
