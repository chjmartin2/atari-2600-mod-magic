"""Exercise the normal Encore export with a known non-dyadic winning mix."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import wave

import numpy as np

from modmagic.convert import Prepared, SampleSettings, Settings, prepare, schedule_voice_events, write_wav
from modmagic.encore_arm.export import stage_player
from modmagic.encore_arm.fit import PhysicalFit
from modmagic.encore_arm.pack import BANK_HEADER_BYTES
from modmagic.encode_workflow import EncodeWorkflow
from modmagic.module import read_mod, sequence
from modmagic.openmpt_fit import plan_bank
from modmagic.openmpt_output import record_cartridge
from modmagic.presets import scope96
from modmagic.z_cartridge import read_cartridge_bytes


class EncoreInterpolationExportTest(unittest.TestCase):
    def test_five_times_sample_wins_is_stored_and_matches_reopened_preview(self):
        source = Path(__file__).resolve().parents[1] / 'examples' / 'Mod-Magic-Demo.mod'
        mod = read_mod(source)
        timeline = sequence(mod)
        settings = replace(scope96(), cartridge_target='tracker', size_kib=512,
                           reference_mode='openmpt48', trace_depth=0)
        options = [SampleSettings(bits=8, mute=(i != 0)) for i in range(len(mod.samples))]
        silent = Prepared(np.zeros(1, dtype=np.int16), b'\0', 1, 8, 1)
        packets = [silent] + [prepare(sample, option) for sample, option in zip(mod.samples, options)]
        events, frames = schedule_voice_events(timeline, packets, settings)

        # Render the independently generated periodic waveform as a known target.
        # The fixture's first instrument loops from its very first PCM point.
        src = packets[1].pcm
        self.assertEqual(packets[1].loop_start, 0)
        taps = np.arange(-7, 9)
        offsets = np.arange(5)[:, None] / 5 - taps
        kernel = np.sinc(offsets) * np.sinc(offsets / 8)
        kernel /= kernel.sum(axis=1, keepdims=True)
        neighbors = src[(np.arange(len(src))[:, None] + taps) % len(src)]
        dense = np.rint(neighbors @ kernel.T).clip(-128, 127).astype(np.int8).ravel()
        packets[1] = Prepared(dense.astype(np.int16), dense.tobytes(), 0, 8, 1)
        scaled = []
        for frame, changes in events:
            notes = changes.copy()
            for channel, (sid, gain, trigger, step, offset) in changes.items():
                if sid == 1:
                    notes[channel] = sid, gain, trigger, 5 * step, 5 * offset
            scaled.append((frame, notes))
        expected = plan_bank(timeline, settings, packets, scaled, frames)
        target = record_cartridge(expected, samples_per_frame=524, physical_encore=True)
        pcm = np.rint(target * 32768).clip(-32768, 32767).astype('<i2')

        masters = []
        save = PhysicalFit.save

        def collect_master(fit, tracker, staged, progress):
            masters.append(tracker)
            return save(fit, tracker, staged, progress)

        def compile_stub(pack, player, count, **kwargs):
            player.write_bytes(b'test firmware')

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            wav = folder / 'known-target.wav'
            write_wav(wav, pcm, 48000)
            settings = replace(settings, reference_wav=str(wav))
            with (patch('modmagic.encore_arm.build.build_player', side_effect=compile_stub),
                  patch.object(PhysicalFit, 'check_timing', return_value={'status': 'Measured', 'passed': True}),
                  patch.object(PhysicalFit, 'save', collect_master)):
                stage, report = stage_player(source, folder / 'known.CU', '2x', controls=settings,
                                             options=options, workflow=EncodeWorkflow(False, False))
                stage.publish()

            search = report['openmpt48_search']
            audit = search['interpolation']
            self.assertTrue(audit['complete'])
            self.assertEqual(audit['selected_factors'], {'1': 5})
            self.assertEqual({trial['factors'][1] for trial in audit['trials']}, set(range(1, 9)))
            self.assertLess(report['song_zimtohrli_dtw_distance'], audit['native_z'])
            bank = (folder / report['bank']).read_bytes()
            self.assertEqual(bank[BANK_HEADER_BYTES:BANK_HEADER_BYTES+len(dense)], dense.tobytes())

            master, = masters
            restored = read_cartridge_bytes(master.rom, master.report, mod, timeline,
                                            Settings(**master.report['settings']))
            reopened = record_cartridge(restored, samples_per_frame=524, physical_encore=True)
            np.testing.assert_array_equal(target, reopened)
            with wave.open(str(folder / report['preview_audio']), 'rb') as w:
                self.assertEqual(w.getframerate(), 48000)
                self.assertEqual(w.readframes(w.getnframes()), pcm.tobytes())
