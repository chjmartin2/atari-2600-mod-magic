from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modmagic.convert import Prepared, SampleSettings, prepare, schedule_voice_events
from modmagic.encore_arm.fit import PhysicalFit
from modmagic.module import read_mod, sequence
from modmagic.presets import scope96
from modmagic.tracker_optimize import convert_tracker
from modmagic.z_export import CartridgeBuilder


class EncoreInterpolationTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = read_mod(Path(__file__).resolve().parents[1] / 'examples/Mod-Magic-Demo.mod')
        cls.timeline = sequence(cls.mod)
        cls.settings = replace(scope96(), end=.3, cartridge_target='tracker', size_kib=64,
                               trace_depth=0, auto_fit=True)
        cls.options = [SampleSettings(bits=8, locked=i != 0) for i in range(len(cls.mod.samples))]
        blank = Prepared(np.zeros(1, np.int16), b'\0', 1, 8, 1)
        packets = [blank] + [prepare(sample, opt) for sample, opt in zip(cls.mod.samples, cls.options)]
        events, frames = schedule_voice_events(cls.timeline, packets, cls.settings)
        cls.anchor = CartridgeBuilder(cls.mod, cls.timeline, cls.settings, compact=True).build_events(
            packets, cls.options, events, frames)

    def choose(self, proof):
        fit = Mock(spec=PhysicalFit)
        fit.accepts.return_value = True
        fit.check_timing.side_effect = proof
        # Deterministic distances exercise selection and proof ordering without
        # depending on small changes in the perceptual model across hosts.
        def measured(comparison, bank):
            factor = bank.report.get('interpolation_factors', {}).get('1', 1)
            z = {3: .1, 5: .2, 1: .3}.get(factor, .5)
            return dict(z=z, snr_db=10., cues=[], guard_vetoes=[], rms=.1, mae=.1)
        with patch('modmagic.tracker_optimize._initial', return_value=(None, None)), \
             patch('modmagic.tracker_optimize._allocations', return_value=[('Original bank', self.anchor)]), \
             patch('modmagic.openmpt_reference.load_reference',
                   return_value=(np.zeros(14400, np.float32), {'normalized_pcm_sha256': 'same-master'})), \
             patch('modmagic.openmpt_output.OpenMPTComparison.measure', measured):
            bank = convert_tracker(self.mod, self.timeline, replace(self.settings, reference_mode='openmpt48'),
                                   self.options, physical_fit=fit, physical_encore=True, playback_spf=524)
        report = bank.report
        selected = report['rom_sha256']
        search = report['openmpt48_search']
        self.assertEqual(search['selected'], selected)
        self.assertEqual(report['pareto_search']['selected'], selected)
        self.assertEqual(report['pareto_search']['incumbents']['song'], selected)
        return search, fit

    def test_failing_best_yields_first_timed_runner_up(self):
        def timing(bank, progress):
            return dict(status='Measured', passed=bank.report['interpolation_factors'] == {'1': 5})
        search, fit = self.choose(timing)
        audit = search['interpolation']
        self.assertEqual(audit['selected_factors'], {'1': 5})
        self.assertEqual(fit.check_timing.call_count, 2)
        self.assertEqual([p['passed'] for p in audit['physical_timing']], [False, True])
        ranked = sorted(search['candidates'], key=lambda row: row['whole_z'])
        self.assertEqual([r['timing_status'] for r in ranked[:2]], ['failed', 'passed'])
        self.assertEqual(search['selected'], ranked[1]['rom_sha256'])

    def test_unavailable_verifier_retains_unexpanded_bank_and_records_limitation(self):
        search, fit = self.choose(lambda bank, progress: {'status': 'Timing measurement unavailable'})
        audit = search['interpolation']
        self.assertEqual(audit['selected_factors'], {})
        self.assertEqual(audit['physical_timing'][0]['status'], 'Timing measurement unavailable')
        expanded = [call.args[0].report.get('interpolation_factors') for call in fit.check_timing.call_args_list]
        self.assertEqual([factors for factors in expanded if factors], [{'1': 3}])
        selected = next(row for row in search['candidates'] if row['rom_sha256'] == search['selected'])
        self.assertEqual(selected['timing_status'], 'unverified')
        self.assertEqual(search['selected'], self.anchor.report['rom_sha256'])
