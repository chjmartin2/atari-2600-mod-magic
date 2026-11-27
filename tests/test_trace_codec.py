"""Check the full selector space, and play packed traces through emitted Thumb."""
from dataclasses import replace
import unittest

import numpy as np

from modmagic import trace_codec as codec, trace_optimizer as optimizer
from modmagic.convert import Prepared, SampleSettings, convert, estimate_size, prepare, save_result
from modmagic.module import Timeline
from modmagic.presets import single_scope
from modmagic.shared_vq import build_prepared, compile_shared_events
import test_fast_audio


class GlobalTraceTests(unittest.TestCase):
    def test_converter_mixes_trace_pcm_vq16_and_native(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod = fixture.make_module()
        wave = np.tile(np.array([-70, -39, -11, 16, 47, 66, 89, 95, 78, 61, 41, 12,
                                 -12, -35, -57, -90], dtype=np.int8), 64)
        mod.samples[2] = replace(mod.samples[2], pcm=wave)
        timeline = fixture.timeline()
        options = [SampleSettings(bits=8) for _ in mod.samples]
        options[0] = replace(options[0], codec='trace24')
        options[1] = replace(options[1], codec='vq16')
        options[2] = replace(options[2], codec='native')
        settings = replace(single_scope(), auto_fit=False, output_dither=True, trace_sections=False)
        result = convert(mod, timeline, settings, options)
        trace, vq, native, pcm = result.prepared[1:5]
        self.assertEqual(trace.bits, codec.TRANSFORM_FORMAT)
        self.assertEqual(vq.bits, 16)
        self.assertGreaterEqual(native.bits, 256)
        self.assertEqual(pcm.bits, 8)
        estimate = estimate_size(mod, timeline, settings, options)
        self.assertEqual(estimate['used_bytes'], result.report['used_bytes'])
        self.assertEqual(estimate['sample_sizes'][0], 18)
        self.assertEqual(sum(estimate[field] for field in ('fixed_bytes','event_bytes','sample_bytes','alignment_bytes')),
                         result.report['used_bytes'])
        fixture.run_audio(result, 15734, wrap_frames=0)
        trained = mod.path.with_suffix('.bin')
        save_result(result, trained)
        restored = convert(mod, timeline, replace(settings, trace_source=str(trained)), options)
        self.assertEqual(restored.rom, result.rom)

    def test_search_matches_full_selector_space(self):
        rng = np.random.default_rng(88)
        pool = rng.integers(-128, 128, codec.POOL_SIZE, dtype=np.int16)
        menus = ((0, 1, 2, 64, 485, 715, 2044, 2047),) * 3
        x = rng.integers(-127, 128, (1, codec.BLOCK)).astype(np.float32)
        w = rng.random(x.shape, dtype=np.float32)
        data = optimizer.Training(x, w)
        chosen = optimizer.search(data, pool, menus)
        runs = optimizer.scaled_runs(pool)
        target = x.reshape(4, 1, 1, codec.RUN)
        weights = w.reshape(target.shape)
        costs = ((runs[None] - target)**2 * weights).sum(-1)
        start = np.arange(codec.POOL_SIZE)
        best = np.inf
        for pattern in range(512):
            path = start
            cost = costs[0].copy()
            for j, menu in enumerate(menus):
                nxt = (path + codec.RUN + menu[(pattern >> (3*j)) & 7]) & codec.POOL_MASK
                edge = (j + 1) * codec.RUN
                error = runs[:, nxt, 0] - runs[:, path, -1] - (x[0, edge] - x[0, edge - 1])
                cost += costs[j+1][:, nxt] + optimizer.JOIN_WEIGHT * min(w[0, edge], w[0, edge-1]) * error**2
                path = nxt
            best = min(best, float(cost.min()))
        _, actual = optimizer.reconstruction(data, pool, menus, chosen)
        self.assertAlmostEqual(actual / best, 1., places=6)

    def test_thumb_wrap_signed_jumps_and_partial_slice(self):
        fixture = test_fast_audio.FastAudioTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        mod = fixture.make_module()
        old = fixture.timeline()
        timeline = Timeline(old.ticks, [], old.duration, [], [], [(0, True)])
        settings = single_scope()
        options = [SampleSettings(bits=8) for _ in mod.samples]
        blank = Prepared(np.zeros(1, np.int16), b'\x88', 1, 4, 1)
        rng = np.random.default_rng(33)
        pool = rng.integers(-128, 128, codec.POOL_SIZE, dtype=np.int16).astype(np.int8)
        menus = ((0, 1, 2, 64, 485, 715, -4, -1),) * 3
        book = codec.make_book(pool.tobytes(), menus)
        samples = [blank]
        for sid, sample in enumerate(mod.samples):
            original = prepare(sample, options[sid])
            if sid >= 3:
                samples.append(original)
                continue
            # Both extremes, then varied starts/gains/skips in the same stream.
            codes = np.r_[0, 0xffffff, rng.integers(0, 1 << 24, 4)]
            packed = book + codec.pack_codes(codes)
            pcm = codec.decode(packed, len(sample.pcm))
            samples.append(replace(original, pcm=pcm, packed=packed, bits=codec.FORMAT))
        result = build_prepared(mod, timeline, settings, options, samples,
                                compile_shared_events(timeline, samples, settings, 256), 1280)
        fixture.run_audio(result, 15734)


if __name__ == '__main__':
    unittest.main()
