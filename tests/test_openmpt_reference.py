from dataclasses import replace
from hashlib import sha256
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from modmagic.convert import Settings
from modmagic.openmpt_reference import load_reference


class ReferenceTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Bundled Windows OpenMPT renderer')
    def test_offline_demo_preview_matches_decoder_wav_samples(self):
        from modmagic.original_playback import bundled_decoder, render_openmpt_raw
        source = Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod'
        decoder = bundled_decoder()
        with TemporaryDirectory() as td:
            folder = Path(td)
            for rate, channels in ((192000, 2), (44100, 1)):
                with self.subTest(rate=rate):
                    raw = folder/'preview.s16'
                    reference = folder/f'{rate}.wav'
                    render_openmpt_raw(decoder, source, .25, rate, channels, raw, None)
                    subprocess.run([decoder, '--batch', '--quiet', '--no-float', '--dither', '0',
                                    '--samplerate', str(rate), '--channels', str(channels),
                                    '--end-time', '.25', '-o', reference, '--', source], check=True)
                    with wave.open(str(reference)) as wav:
                        expected = wav.readframes(rate//4)
                    self.assertTrue(any(expected))
                    self.assertEqual(raw.read_bytes(), expected)

    @staticmethod
    def write_wav(path, input_values, rate=48000):
        with wave.open(str(path),'wb') as wav:
            wav.setparams((1,2,rate,0,'NONE','not compressed'))
            wav.writeframes(input_values.astype('<i2').tobytes())

    def test_signed_levels_and_excerpt_are_bound_to_the_pinned_reference(self):
        with TemporaryDirectory() as td:
            folder=Path(td)
            mod=folder/'song.mod'
            mod.write_bytes(b'fixture')
            path=folder/'reference.wav'
            values=np.arange(-1000,1000,dtype=np.int16)
            self.write_wav(path,values)
            cfg=Settings(start=100/48000,end=200/48000,reference_wav=str(path),
                         reference_mod_sha256=sha256(mod.read_bytes()).hexdigest(),
                         reference_wav_sha256=sha256(path.read_bytes()).hexdigest())
            pcm,proof=load_reference(SimpleNamespace(path=mod),SimpleNamespace(duration=1),cfg)
            np.testing.assert_array_equal(pcm,values[100:200].astype(np.float32)/32768)
            self.assertEqual(proof['normalized_pcm_sha256'],sha256(pcm).hexdigest())
            for incorrect in (replace(cfg,reference_mod_sha256='0'*64),replace(cfg,reference_wav_sha256='1'*64)):
                with self.assertRaises(ValueError):
                    load_reference(SimpleNamespace(path=mod),SimpleNamespace(duration=1),incorrect)

    def test_openmpt_itself_receives_the_high_rate_before_the_48k_conversion(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            mod = folder / 'song.mod'
            mod.write_bytes(b'fixture')
            executable = folder / 'ffmpeg.exe'
            executable.write_bytes(b'test renderer')
            cache = folder / 'cache' / 'OpenMPT48-v1'
            module = SimpleNamespace(path=mod)
            timeline = SimpleNamespace(duration=.05)
            def render(command, progress):
                self.assertLess(command.index('-sample_rate'),command.index('-i'))
                self.assertEqual(command[command.index('-sample_rate')+1],'192000')
                self.assertEqual(command[command.index('-f')+1],'libopenmpt')
                self.assertEqual(command[-2],'s16le')
                Path(command[-1]).write_bytes(np.arange(19200,dtype='<i2').tobytes())
            with patch.dict(os.environ, MODMAGIC_CACHE_DIR=str(cache.parent)), \
                 patch('modmagic.openmpt_reference.shutil.which', return_value=str(executable)), \
                 patch('modmagic.openmpt_reference.run_decoder', side_effect=render) as decoder:
                samples, proof = load_reference(module, timeline, Settings())
                excerpt, hit = load_reference(module, timeline, Settings(start=.01, end=.02))
                self.assertEqual(decoder.call_count, 1)
                self.assertTrue(hit['cache_hit'])
                np.testing.assert_array_equal(excerpt, samples[480:960])
                self.assertEqual(hit['wav_sha256'], proof['wav_sha256'])
                next(cache.glob('*.wav')).write_bytes(b'corrupt')
                repaired, hit = load_reference(module, timeline, Settings())
                self.assertFalse(hit['cache_hit'])
                np.testing.assert_array_equal(samples, repaired)
                self.assertEqual(decoder.call_count, 2)
                mod.write_bytes(b'edited fixture')
                load_reference(module, timeline, Settings())
                self.assertEqual(decoder.call_count, 3)
                executable.write_bytes(b'updated renderer')
                load_reference(module, timeline, Settings())
                self.assertEqual(decoder.call_count, 4)
            self.assertEqual(len(samples),2400)
            self.assertEqual(proof['bits'],16)
