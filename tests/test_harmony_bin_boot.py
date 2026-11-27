"""Optional end-to-end check using the licensed HBIOS supplied by the tester."""
import importlib.util
import os
from pathlib import Path
import unittest

from modmagic.original_2x_transport import transport_image
from validation.harmony_bin_boot import audit_bin


class HarmonyMenuBootTest(unittest.TestCase):
    def test_unknown_firmware_cannot_produce_a_boot_receipt(self):
        with self.assertRaisesRegex(ValueError, 'HBIOS 1.06 NTSC'):
            audit_bin(b'',bytes(32768))

    @unittest.skipUnless(os.getenv('HARMONY_HBIOS_NTSC') and importlib.util.find_spec('unicorn'),
                         'Set HARMONY_HBIOS_NTSC and install Unicorn to run the actual SD menu loader.')
    def test_original_menu_selects_embedded_driver_from_bin_header(self):
        proof = audit_bin(Path(os.environ['HARMONY_HBIOS_NTSC']).read_bytes(),bytes(transport_image({}).rom))
        self.assertEqual(proof['binary']['arm_entry'],0x4000013c)
        self.assertEqual(proof['binary']['eeprom_offset'],0x18400)
        self.assertEqual(proof['binary']['external_bank_commands'],0)
        self.assertEqual(proof['binary'],proof['forced_extension'])
        self.assertEqual(proof['damaged_signature_detector'],0x2400)
