import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from modmagic.encore_arm.gallery_kernel import assemble
from modmagic.encore_arm.preflight import analyze, gallery_driver, preflight


def cartridge(code):
    image = bytearray(32768)
    image[:2048] = gallery_driver()
    image[0xc00:0xc00+len(code)] = code
    return bytes(image)


class StandaloneTimingTests(unittest.TestCase):
    def test_gallery_paths_and_grid_loop(self):
        from modmagic.encore_arm.grid_kernel import assemble_grid
        from modmagic.encore_arm.wide_gallery import assemble as wide
        for code, _ in [assemble(0, True), assemble(0, True, separate_masks=True),
                        assemble_grid(0), wide(0, True), wide(0, False)]:
            result = analyze(cartridge(code), b'bank', {}, 1, 524)
            self.assertTrue(result['raster']['passed'])
            self.assertGreater(result['raster']['callback_to_rom_cycles'], 0)
            self.assertIsNone(result['passed'])

    def test_unrecognized_kernel_and_lower_rate_stay_unverified(self):
        for rate in (131, 262, 524):
            self.assertIsNone(analyze(cartridge(b'changed'), b'bank', {}, 1, rate)['raster'])

    def test_emulator_prediction_does_not_override_card_risk(self):
        plan = {'nominal': {'missed_pairs': 1}, 'slow_card': {'missed_pairs': 3},
                'stella_sd_estimate': {'missed_pairs': 0}}
        result = analyze(cartridge(assemble(0, False)[0]), b'bank', {'placement': plan}, 1, 524)
        self.assertFalse(result['passed'])
        self.assertEqual(result['buffer']['stella_sd_estimate']['missed_pairs'], 0)

    def test_standalone_rejects_predicted_starvation_without_invoking_stella(self):
        estimate = dict(missed_pairs=1, minimum_buffer_samples=0, first_missed_sample=31400)
        with TemporaryDirectory() as directory:
            cart = Path(directory)/'test.CU'
            bank = cart.with_suffix('.BIN')
            cart.write_bytes(cartridge(assemble(0, False)[0]))
            bank.write_bytes(b'bank')
            with patch.dict('os.environ', MODMAGIC_TIMING='standalone'), patch(
                    'modmagic.visual_timing.check_encore_media', side_effect=AssertionError):
                report = preflight(cart, bank, {}, 100, 524, {'placement':{'slow_card':estimate}})
            self.assertFalse(report['passed'])
            self.assertAlmostEqual(report['buffer']['slow_card']['first_missed_seconds'], 1, places=2)
            self.assertFalse(analyze(cart.read_bytes(), b'bad', {'bank_sha256':'other'}, 1, 524)['passed'])
