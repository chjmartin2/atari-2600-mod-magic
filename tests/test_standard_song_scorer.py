import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from modmagic.perceptual import distance_pcm8
from modmagic.dtw_cuda import available_bounds
from modmagic.z_scoring import Analysis48Scorer, StandardSongScorer, _search_library


class StandardSongScorerTests(unittest.TestCase):
    def test_one_frame_and_partial_spectrograms_match_stock(self):
        rng = np.random.default_rng(55)
        for size in (1, 563, 564, 565, 1129):
            with self.subTest(size=size):
                reference = rng.uniform(-.7, .7, size).astype(np.float32)
                trial = -reference
                with Analysis48Scorer(reference) as scorer:
                    self.assertEqual(scorer.score(trial), scorer._uncached_distance(trial))
                    self.assertEqual(scorer.workers, 1)

    def test_cuda_prefix_costs_bound_the_unrestricted_grid(self):
        # More than 513 frames exercises both sides of all three corridors,
        # including interior tile joins and a partial last tile.
        frames = 553
        gpu = available_bounds(_search_library(), 1000)
        if gpu is None:
            self.skipTest('CUDA path certificate unavailable')
        self.addCleanup(gpu.close)
        rng = np.random.default_rng(523)
        reference = rng.normal(size=(frames + 1, 128)).astype(np.float32)
        candidate = np.roll(reference, 21, axis=0)
        candidate[:80] *= .000001
        bounds = np.empty((6, frames + 1), dtype=np.float64)
        self.assertEqual(gpu._compute(reference.ctypes.data, candidate.ctypes.data,
                                      frames, frames, bounds.ctypes.data), 0)
        # Force several row strips, including a final partial strip.
        gpu.stripe_rows = 128
        streamed = np.empty_like(bounds)
        self.assertEqual(gpu._compute(reference.ctypes.data, candidate.ctypes.data,
                                      frames, frames, streamed.ctypes.data), 0)
        guided = None
        if gpu.guided:
            row = np.arange(frames+1,dtype=np.int32)
            # Widening and narrowing in one-cell increments creates zero-,
            # one- and two-column jumps between adjacent row edges.
            radius=np.clip(20+np.minimum(row-120,370-row),20,100)
            limits=np.column_stack((np.maximum(1,row-radius),np.minimum(frames,row+radius)))
            guided=np.empty((9,frames+1),dtype=np.float64)
            self.assertEqual(gpu._compute(reference.ctypes.data, candidate.ctypes.data, frames, frames,
                                          guided.ctypes.data,limits.ctypes.data),0)
        previous = np.full(frames + 1, np.inf)
        previous[0] = 0.
        current = np.full_like(previous, np.inf)
        powers = float(np.float32(.32264042946823823))
        for i in range(1, frames + 1):
            # Upstream subtracts in binary32 before summing squares in double.
            delta = (reference[i] - candidate[1:]).astype(np.float64)
            costs = np.einsum('ij,ij->i', delta, delta) ** powers
            for j, cost in enumerate(costs, 1):
                current[j] = min(previous[j-1] + .90394786214451761 * cost,
                                 min(previous[j], current[j-1]) + cost)
            for k, offset in enumerate((-33, 33, -129, 129, -513, 513)):
                j = i + offset
                if 1 <= j <= frames:
                    self.assertEqual(streamed[k, i], bounds[k, i])
                    self.assertLessEqual(bounds[k, i], current[j])
                    self.assertGreaterEqual(bounds[k, i], 0.)
            if guided is not None:
                first,last=limits[i]
                for edge,j in enumerate((first-1,last+1,last+2),6):
                    if 1 <= j <= frames:
                        self.assertGreaterEqual(guided[edge,i],0.)
                        self.assertLessEqual(guided[edge,i],current[j])
            previous, current = current, previous
            current[0] = np.inf

    def test_certified_scores_and_allocation_failure_match_stock_exactly(self):
        rng = np.random.default_rng(138)
        noise = rng.normal(0., .14, 14 * 48000).astype(np.float32)
        noise[:24000] = 0.
        trial = np.roll(noise, 5601)
        trial[len(trial)//2:] *= .09
        with patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 1000), Analysis48Scorer(noise) as scorer:
            if scorer._gpu is None:
                self.skipTest('CUDA path certificate unavailable')
            expected = scorer._uncached_distance(trial)
            self.assertEqual(scorer.score(trial), expected)
            self.assertEqual(scorer.score(noise), 0.)
            self.assertGreaterEqual(scorer.certified_scores, 1)
            # Failure while building bounds takes the regular, unrestricted
            # path with the spectra already analyzed for this comparison.
            before = scorer.unrestricted_cpu_scores
            with patch.object(scorer._gpu, 'callback', type(scorer._gpu.callback)(lambda *args: 1)):
                self.assertEqual(scorer.score(trial), expected)
            self.assertEqual(scorer.unrestricted_cpu_scores, before + 1)

    def test_parallel_cache_preserves_distinct_exact_recordings(self):
        reference = np.random.default_rng(192).uniform(-.8, .8, 88710).astype(np.float32)
        candidates = [np.roll(reference, offset) for offset in (34, 76, 482, 966)]
        with TemporaryDirectory() as folder, patch.dict('os.environ', MODMAGIC_CACHE_DIR=folder), \
                patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 0):
            with Analysis48Scorer(reference) as first, ThreadPoolExecutor(4) as pool:
                expected = [first._uncached_distance(candidate) for candidate in candidates]
                self.assertEqual(list(pool.map(first.score, candidates)), expected)
                self.assertEqual(first.unrestricted_cpu_scores, len(candidates))
            with Analysis48Scorer(reference.copy()) as second, ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(second.score, candidates[::-1])), expected[::-1])
                self.assertEqual(second.cached_scores, len(candidates))

    def test_silent_ties_and_off_diagonal_alignment(self):
        frames = 12 * 48000
        ref = np.zeros(frames, dtype=np.float32)
        with patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 1000), Analysis48Scorer(ref) as scorer:
            if scorer._gpu is None:
                self.skipTest('CUDA path certificate unavailable')
            self.assertEqual(scorer.score(ref), scorer._uncached_distance(ref))
            self.assertEqual(scorer.certified_scores, 1)
        pulse = np.random.default_rng(227).uniform(-.7,.7,2*48000).astype(np.float32)
        ref[:len(pulse)] = pulse
        shifted = np.roll(ref, 4*48000)
        with patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 1000), Analysis48Scorer(ref) as scorer:
            self.assertEqual(scorer.score(shifted), scorer._uncached_distance(shifted))

    def test_late_time_warp_requires_independent_suffix_certificates(self):
        rng = np.random.default_rng(423)
        t = np.arange(21 * 48000) / 48000
        ref = rng.uniform(-.6,.6,len(t)).astype(np.float32)
        ref = (ref * np.sin(2*np.pi*t*1.33)**4).astype(np.float32)
        ref[-48000:] = 0
        trial = ref.copy()
        start = 12 * 48000
        trial[start:] = ref[np.minimum(np.arange(start,len(ref))+60000,len(ref)-1)]
        other = trial.copy()
        other[2000:4000] *= .9
        with patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 1000), Analysis48Scorer(ref) as scorer:
            if scorer._gpu is None or not scorer._gpu.guided:
                self.skipTest('Requires the tapered CUDA certificate')
            for candidate in (trial, other):
                self.assertEqual(scorer.score(candidate), scorer._uncached_distance(candidate))
            self.assertEqual(scorer.tapered_scores, 2)

    @unittest.skipUnless(_search_library(), 'Requires the cached native scorer')
    def test_reopens_exact_scores_across_sessions_and_invalidates_changed_inputs(self):
        ref = np.linspace(-.95, .93, 65536, dtype=np.float32)
        trial = np.roll(ref, 186)
        with TemporaryDirectory() as folder, patch.dict('os.environ', MODMAGIC_CACHE_DIR=folder), \
                patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 0):
            with Analysis48Scorer(ref) as scorer:
                expected = scorer.score(trial)
            with Analysis48Scorer(ref.copy()) as scorer:
                with patch.object(scorer, '_prepare_reference', side_effect=AssertionError('unexpected native work')):
                    self.assertEqual(scorer.score(trial.copy()), expected)
                # Following a hit this session must still initialize on a changed candidate.
                self.assertEqual(scorer.score(ref), 0.)
            with Analysis48Scorer(ref) as scorer, \
                    patch.object(scorer, '_prepare_reference', side_effect=AssertionError('uncached zero')):
                self.assertEqual(scorer.score(ref), 0.)
            for reference, candidate in [(trial, trial), (trial, ref)]:
                with Analysis48Scorer(reference) as scorer, \
                        patch.object(scorer, '_prepare_reference', wraps=scorer._prepare_reference) as prepare:
                    scorer.score(candidate)
                    prepare.assert_called_once()
            with patch('modmagic.distance_cache.scorer_signature', return_value=b'different scorer'), \
                    Analysis48Scorer(ref) as scorer, \
                    patch.object(scorer, '_prepare_reference', wraps=scorer._prepare_reference) as prepare:
                self.assertEqual(scorer.score(trial), expected)
                prepare.assert_called_once()

    @unittest.skipUnless(_search_library(), 'Requires the cached native scorer')
    def test_cache_failure_still_computes_the_native_score(self):
        original = np.arange(-100, 100, dtype=np.int8)
        with TemporaryDirectory() as folder, patch('modmagic.z_scoring._CACHE_MIN_SECONDS', 0):
            invalid = Path(folder) / 'file'
            invalid.touch()
            with patch.dict('os.environ', MODMAGIC_CACHE_DIR=str(invalid)), \
                    StandardSongScorer(original, 7867.13) as scorer:
                self.assertEqual(scorer.score(original[::-1]),
                                 distance_pcm8(original, original[::-1], 7867.13, time_warp=True))

    def test_tiled_dtw_matches_stock_and_preserves_cached_reference(self):
        # Multi-tile, non-integer clock, partial final tile and strongly
        # differing envelopes require the same boundaries and energy scaling.
        rng = np.random.default_rng(1709)
        rate = 15734.26
        original = rng.integers(-120, 121, 66001, dtype=np.int8)
        shifted = np.roll(original, 1703)
        quiet = (original // 5).astype(np.int8)
        with StandardSongScorer(original, rate) as scorer:
            expected = distance_pcm8(original, shifted, rate, time_warp=True)
            self.assertEqual(scorer.score(shifted), expected)
            self.assertEqual(scorer.score(quiet), distance_pcm8(original, quiet, rate, time_warp=True))
            self.assertEqual(scorer.score(shifted), expected)
            self.assertEqual(scorer.score(original), 0.)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            scorer.score(original)

    def test_stock_fallback_and_duration_validation(self):
        a = np.arange(-100, 100, dtype=np.int8)
        with patch('modmagic.z_scoring._search_library', return_value=None):
            with StandardSongScorer(a, 7867.13) as scorer:
                self.assertEqual(scorer.score(a[::-1]), distance_pcm8(a, a[::-1], 7867.13, time_warp=True))
                with self.assertRaisesRegex(ValueError, 'duration'):
                    scorer.score(a[:-1])
