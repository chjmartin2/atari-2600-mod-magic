import unittest
from unittest.mock import patch

import numpy as np

from modmagic import flex_search, trace_cuda
from modmagic.flex_trace import Book, Geometry, decode_blocks, seed_skips
from modmagic.pareto_cuda import CudaError
from modmagic.progress import Cancelled


def fixture(points=100, rows=35, width=3):
    rng = np.random.default_rng(45)
    g = Geometry(2048, points, width)
    raw_pool = rng.integers(-128, 128, g.pool_size, dtype=np.int8).tobytes()
    book = Book(g, raw_pool, seed_skips(g))
    x = rng.integers(-128, 128, (rows, points)).astype(np.float32)
    return book, x, np.ones_like(x)


class TraceCudaFallbackTests(unittest.TestCase):
    def test_skip_before_driver_load_for_ineligible_and_unprofitable_work(self):
        book, x, w = fixture(rows=8, width=4)
        with patch.object(trace_cuda, '_gpu') as driver:
            for weights, eligible in [(w, np.ones(2048, bool)), (w * np.nan, None), (-w, None)]:
                self.assertIsNone(trace_cuda.assign_exact(book, x, weights, eligible, None))
            self.assertIsNone(trace_cuda.assign_exact(book, x[:1], w[:1], None, None))
            narrow, x, w = fixture(rows=8)
            self.assertIsNone(trace_cuda.assign_exact(narrow, x, w * .01, None, None))
            driver.assert_not_called()

    def test_lost_device_falls_back_to_cpu(self):
        book, x, w = fixture(rows=8)
        with patch.object(trace_cuda, '_unavailable', True):
            expected = flex_search.assign(book, x, w, 0)
        with patch.object(trace_cuda, '_unavailable', False), patch.object(trace_cuda, '_gpu'), \
                patch.object(trace_cuda, '_batch', side_effect=CudaError('lost context')) as batch:
            np.testing.assert_array_equal(flex_search.assign(book, x, w, 0), expected)
            np.testing.assert_array_equal(flex_search.assign(book, x, w, 0), expected)
            self.assertEqual(batch.call_count, 1)


class TraceDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            trace_cuda._gpu()
        except (OSError, CudaError, AttributeError) as exc:
            raise unittest.SkipTest(f'CUDA driver or Trace kernel unavailable: {exc}')

    def parity(self, book, x, w):
        progress = []
        result = trace_cuda.assign_exact(book, x, w, None, progress.append)
        self.assertIsNotNone(result)
        self.assertEqual(progress[-1], len(x))
        with patch.object(trace_cuda, '_unavailable', True):
            expected = flex_search.assign(book, x, w, 0)
        np.testing.assert_array_equal(result, expected)
        return result

    def test_signed_samples_odd_run_mask_tail_reverse_and_strided_starts(self):
        for width in (2, 3, 4):
            with self.subTest(width=width):
                book, x, w = fixture(width=width)
                g = book.geometry
                reverse = np.uint32((g.reverse_mode << g.mode_shift) | 21)
                x[0] = decode_blocks(book, np.array([reverse]))[0]
                w[-1, 17:] = 0
                codes = self.parity(book, x, w)
                self.assertEqual(int(codes[0] >> g.mode_shift), g.reverse_mode)

    def test_weighted_costs_keep_host_rounding(self):
        book, x, w = fixture(rows=19, width=4)
        rng = np.random.default_rng(738)
        x += rng.uniform(-.1, .1, x.shape).astype(np.float32)
        x = np.clip(x, -128, 127)
        w[:] = rng.uniform(1e-7, .07, w.shape)
        w[-1, -3:] = 0
        self.parity(book, x, w)

    def test_equal_minima_pick_first_mode_start_and_link(self):
        book, x, w = fixture(points=512, rows=8, width=4)
        # A nonzero constant pool and duplicate wrapping skips tie all starts
        # and all joins without making all gain modes equal.
        g = book.geometry
        skips = ((g.pool_size - 1,) * g.skip_count,) * 3
        book = Book(g, bytes([127]) * g.pool_size, skips)
        x[:] = 127
        w[0] = 0
        codes = self.parity(book, x, w)
        self.assertEqual(codes[0], 0)
        self.assertTrue(np.all(codes[1:] == 11 << g.mode_shift))

    def test_stop_after_one_batch(self):
        book, x, w = fixture(rows=33)
        seen = []
        def stop(count):
            seen.append(count)
            raise Cancelled()
        with self.assertRaises(Cancelled):
            trace_cuda.assign_exact(book, x, w, None, stop)
        self.assertEqual(seen, [32])
