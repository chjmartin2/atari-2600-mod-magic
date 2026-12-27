import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lfds.audio_io import prepare_pcm8, read_audio


class AudioInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def wav(self, name, values, width, rate=16000):
        path = self.folder / name
        x = np.asarray(values)
        channels = x.shape[1] if x.ndim == 2 else 1
        if width == 1:
            data = (x + 128).astype(np.uint8).tobytes()
        elif width == 3:
            data = x.astype("<i4").reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        else:
            data = x.astype(f"<i{width}").tobytes()
        with wave.open(str(path), "wb") as out:
            out.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            out.writeframes(data)
        return path

    def test_wav_bit_depths_share_digitally_fixed_pcm8_scale(self):
        levels = np.array([-128, -127, -64, -1, 0, 1, 32, 64, 127], dtype=np.int64)
        for width in (1, 2, 3, 4):
            source = read_audio(self.wav(f"{width}.wav", levels * 256**(width - 1), width))
            pcm, info = prepare_pcm8(source, source.rate_hz)
            np.testing.assert_array_equal(pcm, levels)
            self.assertEqual(pcm.dtype, np.int8)
            self.assertEqual(info["resampling"], "none")

    def test_stereo_downmix_and_no_per_file_normalization(self):
        # Integer headroom and a 180-degree phase difference exercise both
        # fixed calibration and a genuine stereo cancellation.
        stereo = [[16384, 16384], [-16384, 16384], [0, 8192], [-32768, -32768]]
        path = self.wav("stereo.wav", stereo, 2)
        pcm, info = prepare_pcm8(read_audio(path), 16000)
        np.testing.assert_array_equal(pcm, [64, 0, 16, -128])
        self.assertEqual(info["channel_mix"], "(L + R) / 2")
        path = self.wav("quieter.wav", np.asarray(stereo) // 2, 2)
        np.testing.assert_array_equal(prepare_pcm8(read_audio(path), 16000)[0], pcm // 2)

    def test_npy_requires_explicit_clock_and_retains_native_samples(self):
        path = self.folder / "native.npy"
        x = np.arange(-128, 128, dtype=np.int8)
        np.save(path, x)
        with self.assertRaisesRegex(ValueError, "source sample rate"):
            read_audio(path)
        pcm, info = prepare_pcm8(read_audio(path, npy_rate=15734.26), 15734.26)
        np.testing.assert_array_equal(pcm, x)
        self.assertEqual(info["source_rate_hz"], 15734.26)

    def test_duration_rounding_only_at_end_and_only_if_clocks_differ(self):
        source = read_audio(self.wav("8k.wav", [4096] * 400, 2, rate=8000))
        natural, _ = prepare_pcm8(source, 16000)
        self.assertEqual(len(natural), 800)
        padded, info = prepare_pcm8(source, 16000, reference_frames=801, reference_clock=(801, 16000))
        np.testing.assert_array_equal(padded[:-1], natural)
        self.assertEqual(padded[-1], natural[-1])
        self.assertEqual(info["endpoint_adjustment_frames"], 1)
        trimmed, info = prepare_pcm8(source, 16000, reference_frames=799, reference_clock=(799, 16000))
        np.testing.assert_array_equal(trimmed, natural[:-1])
        self.assertEqual(info["endpoint_adjustment_frames"], -1)
        with self.assertRaisesRegex(ValueError, "duration mismatch"):
            prepare_pcm8(source, 16000, reference_frames=802, reference_clock=(802, 16000))
        with self.assertRaisesRegex(ValueError, "duration mismatch"):
            prepare_pcm8(source, 8000, reference_frames=401)

    def test_wav_truncation_and_unsupported_channels(self):
        path = self.wav("bad.wav", [1, 2, 3, 4], 2)
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_audio(path)
        with self.assertRaisesRegex(ValueError, "known downmix"):
            read_audio(self.wav("surround.wav", [[0, 0, 0]], 2))

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "optional libsndfile inputs")
    def test_flac_and_float_wav_share_the_pcm_calibration(self):
        import soundfile as sf
        levels = np.array([-.5, -.125, 0., .125, .5])
        for format_name, subtype in (("FLAC", "PCM_24"), ("WAV", "FLOAT")):
            path = self.folder / ("optional." + format_name.lower())
            sf.write(path, levels, 16000, format=format_name, subtype=subtype)
            pcm, _ = prepare_pcm8(read_audio(path), 16000)
            np.testing.assert_array_equal(pcm, [-64, -16, 0, 16, 64])


if __name__ == "__main__":
    unittest.main()
