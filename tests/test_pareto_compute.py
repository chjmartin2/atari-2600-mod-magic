import math
import unittest
from unittest.mock import patch

import numpy as np

from modmagic.pareto_compute import make_backend
from modmagic.pareto_cuda import CudaError


class ParetoComputeTests(unittest.TestCase):
    def backend(self, reference, rate=15734.26, mode="serial"):
        result = make_backend(reference, rate, mode=mode)
        self.addCleanup(result.close)
        return result

    def test_signed_waveform_and_envelope_do_not_bridge_gaps(self):
        ref = np.array([-128, -128, -128, 52, 52, 0, 0, 0, 0], np.int8)
        pcm = np.array([127, 127, 127, -72, -72, 0, 1, 0, 0], np.int8)
        # At 200 Hz the envelope window is 6 samples. Two shorter spans each
        # get their own frame. Out-of-cue changes never enter either result.
        backend = self.backend(ref, rate=200)
        rms, mae, level = backend.waveform(pcm, ((0, 3), (5, 9)))
        self.assertAlmostEqual(rms, math.sqrt((3*255**2 + 1) / 7))
        self.assertAlmostEqual(mae, (3*255 + 1) / 7)
        expected = (abs(20*math.log10(127/128)) + 60 + 20*math.log10(0.5/128)) / 2
        self.assertAlmostEqual(level, expected)

    def test_fft_power_and_padding_match_independent_fft(self):
        rng = np.random.default_rng(372)
        ref = rng.integers(-128, 128, 6000, dtype=np.int8)
        pcm = rng.integers(-128, 128, 6000, dtype=np.int8)
        samples = ((5, 9), (377, 899), (1200, 4219), (377, 899))
        rate = 7867
        window = np.hanning(512)
        freq = np.arange(257)*rate/512
        edges = np.geomspace(80, rate/2, 17)

        def feature(x):
            left = (512-len(x))//2
            frame = np.pad(x, (left, 512-len(x)-left))
            p = abs(np.fft.fft(window*frame)[:257])**2
            p[1:-1] *= 2
            result = []
            for band in range(16):
                upper = freq <= edges[band+1] if band == 15 else freq < edges[band+1]
                power = sum(p[(freq >= edges[band]) & upper]) / (128**2*512*sum(window**2))
                result.append(10*math.log10(max(power, 1e-6)))
            return np.array(result)

        expected = []
        for a, b in samples:
            if b-a <= 512:
                sections = [(a, b)]
            else:
                starts = sorted(set(list(range(a, b-511, 128)) + [b-512]))
                sections = [(i, i+512) for i in starts]
            expected.append(np.mean([abs(feature(ref[i:j])-feature(pcm[i:j])) for i, j in sections]))
        cpu = self.backend(ref, rate, "cpu")
        np.testing.assert_allclose(cpu.spectral_many(pcm, samples), expected, atol=1e-12, rtol=0)
        self.assertFalse(cpu.last_spectral_cuda)

    def test_cuda_matches_canonical_fft_and_integer_reductions(self):
        rng = np.random.default_rng(193)
        ref = rng.integers(-127, 128, 400_000, dtype=np.int8)
        pcm = rng.integers(-128, 128, len(ref), dtype=np.int8)
        cpu = self.backend(ref)
        gpu = self.backend(ref, mode="cuda")
        if not gpu.gpu:
            self.skipTest(str(gpu.fallback_reason))
        spans = ((0, 3), (237, 9315), (9900, 20080), (993, 1993))
        self.assertEqual(gpu.waveform(pcm, spans), cpu.waveform(pcm, spans))
        np.testing.assert_allclose(gpu.spectral_many(pcm, spans), cpu.spectral_many(pcm, spans),
                                   atol=1e-10, rtol=0)
        self.assertTrue(gpu.last_spectral_cuda)
        self.assertEqual(gpu.spectral_many(ref, spans), [0.0]*len(spans))
        self.assertEqual(gpu.spectral_many(-ref, spans), [0.0]*len(spans))
        self.assertEqual(gpu.waveform(pcm, ((0, len(ref)),)), cpu.waveform(pcm, ((0, len(ref)),)))
        self.assertEqual(gpu.spectral_many(pcm, spans, exact=True), cpu.spectral_many(pcm, spans))
        self.assertFalse(gpu.last_spectral_cuda)
        self.assertEqual(gpu.describe()["wave_gpu_calls"], 2)

    def test_no_driver_and_failed_runtime_fall_back_to_cpu(self):
        ref = np.zeros(7000, dtype=np.int8)
        pcm = np.full_like(ref, 32)
        spans = ((310, 1622),)
        cpu = self.backend(ref, mode="cpu")
        with patch("modmagic.pareto_compute.CudaMetrics", side_effect=OSError("no installed driver")):
            unavailable = self.backend(ref, mode="auto")
        self.assertIsNone(unavailable.gpu)
        self.assertEqual(unavailable.spectral_many(pcm, spans), cpu.spectral_many(pcm, spans))
        with patch("modmagic.pareto_compute.CudaMetrics") as driver:
            driver.return_value.measure.side_effect = CudaError("lost context")
            failed = self.backend(ref, mode="cuda")
            self.assertEqual(failed.spectral_many(pcm, spans), cpu.spectral_many(pcm, spans))
            self.assertIsNone(failed.gpu)
            self.assertEqual(failed.describe()["fallback_reason"], "lost context")
            driver.return_value.close.assert_called_once()

    def test_reference_is_private_and_candidate_can_be_reused(self):
        ref = np.zeros(1000, dtype=np.int8)
        pcm = ref.copy()
        backend = self.backend(ref)
        ref[:] = 9
        self.assertEqual(backend.waveform(pcm, ((0, len(ref)),)), (0.0, 0.0, 0.0))
        pcm[:] = 11
        self.assertEqual(backend.waveform(pcm, ((0, len(ref)),))[:2], (11.0, 11.0))
