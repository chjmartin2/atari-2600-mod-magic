import unittest

from modmagic.interpolation_search import FACTORS, search_interpolations
from modmagic.joint_optimize import SearchTimeUp
from modmagic.progress import Cancelled
from modmagic.z_encoder import CandidateDoesNotFit


class Planner:
    eligible_ids = (1, 2, 3)

    def trial(self, factors):
        if factors.get(1) == 8:
            raise CandidateDoesNotFit('Instrument exceeds 65,535 points')
        return tuple(sorted(factors.items()))


class InterpolationSearchTests(unittest.TestCase):
    def test_individual_native_can_win_when_all_native_is_too_large(self):
        class LimitedBank(Planner):
            def trial(self, factors):
                if len(factors)>1:
                    raise CandidateDoesNotFit('Combined instruments exceed the bank')
                return super().trial(factors)

        def measure(candidate,label):
            return dict(rom_sha256=str(candidate),guard_vetoes=[],
                        whole_z=.2 if candidate==((2,1),) else 1.)

        audit=search_interpolations(LimitedBank(),measure,anchor_z=.4,individual_native=True)
        rows={tuple(sorted(row['factors'].items())):row for row in audit['trials']}
        self.assertEqual(rows[((1,1),(2,1),(3,1))]['status'],'infeasible')
        self.assertEqual(rows[((2,1),)]['whole_z'],.2)

    def test_rates_guards_size_and_combined_whole_song(self):
        scored = set()
        scores = {((1, 3),): .2, ((2, 5),): .3, ((3, 7),): .4,
                  ((1, 3), (2, 5)): .8, ((1, 3), (3, 7)): .1}
        def measure(candidate, label):
            self.assertNotIn(candidate, scored)
            scored.add(candidate)
            vetoes = ['tone'] if candidate == ((1, 4),) else []
            return dict(rom_sha256=str(candidate), guard_vetoes=vetoes,
                        whole_z=.01 if vetoes else scores.get(candidate, 1.))
        audit = search_interpolations(Planner(), measure, anchor_z=.5)
        self.assertTrue(audit['complete'])
        rows = {tuple(sorted(row['factors'].items())): row for row in audit['trials']}
        self.assertEqual(rows[((1, 4),)]['status'], 'guard veto')
        for factor in (1, *FACTORS):
            self.assertIn(((1,factor),(2,factor),(3,factor)), rows)
        for sid in Planner.eligible_ids:
            for factor in FACTORS:
                self.assertIn(((sid, factor),), rows)
        self.assertEqual(rows[((1,8),)]['status'], 'infeasible')
        self.assertIn(((1,3),(2,5)), scored)
        self.assertIn(((1,3),(3,7)), scored)

    def test_deadline_records_partial_search_and_stop_propagates(self):
        def deadline(*args):
            raise SearchTimeUp()
        def stop(*args):
            raise Cancelled()
        result = search_interpolations(Planner(), None, checkpoint=deadline)
        self.assertFalse(result['complete'])
        self.assertEqual(result['trials'], [])
        with self.assertRaises(Cancelled):
            search_interpolations(Planner(), None, checkpoint=stop)
