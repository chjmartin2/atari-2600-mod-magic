import json
import unittest

import numpy as np

from modmagic.pareto_space import ParetoSpace, dominates


class InstrumentedBackend:
    """An intentionally simple spectral measure for testing cue routing and reuse."""
    def __init__(self, reference):
        self.reference = reference
        self.wave_calls = []
        self.spectral_calls = []
        self.closed = False

    def waveform(self, pcm, spans):
        self.wave_calls.append(spans)
        x = np.concatenate([pcm[a:b] for a, b in spans]).astype(float)
        y = np.concatenate([self.reference[a:b] for a, b in spans]).astype(float)
        error = x - y
        return np.sqrt(np.mean(error**2)), np.mean(np.abs(error)), abs(x.mean()-y.mean())

    def spectral_many(self, pcm, spans):
        self.spectral_calls.append(spans)
        return [np.abs(pcm[a:b].astype(float)-self.reference[a:b]).mean() for a,b in spans]

    def describe(self):
        return {"device": "instrumented", "batches": len(self.spectral_calls)}

    def close(self):
        self.closed = True


class ParetoSpaceTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros(24, dtype=np.int8)
        self.groups = {0: [(0, 24)], 4: [(0, 4), (8, 12)], 6: [(8, 12), (16, 20)]}
        self.backend = InstrumentedBackend(self.ref)
        self.space = ParetoSpace(self.ref, 15734.26, self.groups, backend=self.backend)
        self.addCleanup(self.space.close)

    def observe(self, pcm, z, label, cost=32500, **kwargs):
        return self.space.observe(pcm, z, candidate_id=label, occupied_bytes=cost, stage="test", **kwargs)

    def test_strict_dominance_has_no_scalar_tie_break(self):
        self.assertTrue(dominates((0, 2), (0, 3)))
        self.assertFalse(dominates((0, 3), (1, 2)))
        self.assertFalse(dominates((1, 2), (1, 2)))
        with self.assertRaises(ValueError):
            dominates((1, 2), (1,))

    def test_competing_z_and_wave_errors_stay_until_a_true_dominator(self):
        a = self.observe(np.full_like(self.ref, 4), .1, "a")
        b = self.observe(np.full_like(self.ref, 2), .2, "b")
        self.assertEqual(a["frontier"], ["a"])
        self.assertEqual(b["frontier"], ["a", "b"])
        tie = self.observe(np.full_like(self.ref, 4), .1, "a2", cost=32768)
        self.assertEqual(tie["frontier"], ["a", "b", "a2"])
        c = self.observe(np.full_like(self.ref, 1), .05, "c", cost=32768)
        self.assertEqual(c["frontier"], ["c"])
        self.assertEqual(c["removed"], ["a", "b", "a2"])
        self.assertEqual(self.space.frontier(max_bytes=32500), ["a", "b"])
        self.assertEqual([p["on_frontier"] for p in self.space.summary()["points"]],
                         [False, False, False, True])

    def test_byte_fronts_preserve_more_compact_sample_alternatives(self):
        local = {"instruments": [4], "spans": [(0, 4), (3, 5), (8, 10)]}
        for cost, value in [(100, 4), (99, 5), (101, 4), (102, 3)]:
            self.observe(np.full_like(self.ref, value), .3, str(cost), cost, **local)
        self.assertEqual(self.space.frontier("sample:4"), ["100", "99", "102"])
        self.assertEqual(self.space.frontier("sample:4", max_bytes=101), ["100", "101"])
        self.assertEqual(self.backend.wave_calls[-1], ((0, 5), (8, 10)))
        # A newly measured score for the same cartridge through another set of
        # excerpts is a distinct front. Repeat sightings in the same scope are cheap.
        previous = self.observe(np.full_like(self.ref, 4), .3, "100", 100, **local)
        self.assertFalse(previous["fresh"])
        fresh = self.observe(self.ref, 0, "100", 100, instruments=(4,), spans=[(0, 4)])
        self.assertNotEqual(fresh["scope"], previous["scope"])
        self.assertTrue(fresh["fresh"])
        self.assertEqual(len(self.space.summary()["points"]), 5)

    def test_spectral_axis_groups_by_tracker_instrument_and_caches_repeated_pcm(self):
        pcm = self.ref.copy()
        pcm[0:4] = 2
        pcm[8:12] = 4
        pcm[16:20] = 12
        event = self.observe(pcm, .02, "all")
        self.assertEqual(event["values"][3], 8)  # max((2+4)/2, (4+12)/2)
        self.assertEqual(event["worst_cue_instrument"], 6)
        self.assertEqual(self.backend.spectral_calls, [((0, 4), (8, 12), (16, 20))])
        local = self.observe(pcm, .01, "all", instruments=(4,), spans=[(0,4)])
        self.assertEqual(local["values"][3], 3)
        self.assertEqual(local["worst_cue_instrument"], 4)
        pcm[0:4] = 7
        self.observe(pcm, .1, "other")
        self.assertEqual(self.backend.spectral_calls[-1], ((0, 4),))
        self.assertNotIn("0", self.space.summary()["instrument_cues"])
        self.assertEqual(len(json.loads(json.dumps(self.space.summary(), allow_nan=False))["axes"]), 5)

    def test_legal_inputs_and_resource_release(self):
        for bad in [float("nan"), -1., 1.1]:
            with self.assertRaises(ValueError):
                self.observe(self.ref, bad, "bad")
        with self.assertRaises(ValueError):
            self.observe(self.ref, .5, "big", 32769)
        with self.assertRaises(ValueError):
            self.observe(self.ref.astype(float), .1, "float")
        with self.assertRaises(ValueError):
            self.observe(self.ref, .1, "local", instruments=(4,))
        self.observe(self.ref, 0, "one")
        self.space.close()
        self.space.close()
        self.assertTrue(self.backend.closed)
        self.assertEqual(self.space.summary()["frontiers"], {"song": ["one"]})
        with self.assertRaises(RuntimeError):
            self.observe(self.ref, 0, "closed")
