from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from modmagic.original_2x_transport import transport_image
from modmagic.stella_play import original_2x_file, playback_command


class StellaLaunchTests(unittest.TestCase):
    def test_encore_cu_mounts_only_its_matching_bank(self):
        import hashlib
        import json
        with TemporaryDirectory() as folder:
            root=Path(folder)
            rom,bank=root/'SONG2X.CU',root/'SAMPLES.BIN'
            rom.write_bytes(b'player')
            bank.write_bytes(b'samples')
            info=dict(bank=bank.name,bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
                      player_sha256=hashlib.sha256(rom.read_bytes()).hexdigest())
            rom.with_suffix('.json').write_text(json.dumps(info))
            self.assertEqual(playback_command(None,rom,{},root)[-2:],['--bank',str(bank.resolve())])
            bank.write_bytes(b'different samples')
            with self.assertRaisesRegex(OSError,'bank'):
                playback_command(None,rom,{},root)
            rom.write_bytes(b'different player')
            with self.assertRaisesRegex(OSError,'report'):
                playback_command(None,rom,{},root)
    def test_one_file_original_2x_selects_overlap_core(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cartridge = transport_image({}).rom
            other = bytearray(cartridge)
            other[0x1800:0x1808] = bytes(8)
            for extension in ('.BIN', '.cu'):
                with self.subTest(extension=extension):
                    rom = root / ('MYSONG' + extension)
                    rom.write_bytes(cartridge)
                    self.assertTrue(original_2x_file(rom))
                    args = playback_command('Stella', rom, {}, root/'profile')
                    self.assertEqual(args[1:], ['-m', 'modmagic.stella_original', str(rom.resolve())])
                    # Another cartridge can use the same bus dispatcher.
                    rom.write_bytes(other)
                    self.assertFalse(original_2x_file(rom))
                    self.assertEqual(playback_command('Stella',rom,{},root/'profile')[0], 'Stella')

    def test_private_realtime_profile_and_legacy_rom(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            args = playback_command('Stella', root/'legacy.bin', {}, root/'profile')
            self.assertTrue((root/'profile').is_dir())
            fields = dict(zip(args[1:-1:2], args[2:-1:2]))
            self.assertEqual(fields['-speed'], '1.0')
            self.assertEqual(fields['-type'], 'CDF')
            self.assertEqual(fields['-dev.thumb.cyclefactor'], '1.05')
            self.assertEqual(fields['-basedir'], str(root/'profile'))
            self.assertEqual(fields['-dev.timemachine'], '0')
            self.assertEqual(fields['-plr.timemachine'], '0')

    def test_dual_and_external_mapper_have_appropriate_options(self):
        with TemporaryDirectory() as folder:
            args = playback_command('Stella','dual.bin',{'settings':{'dual_volume':True}},folder)
            self.assertEqual(args[args.index('-dev.thumb.cyclefactor')+1], '1.00')
            for rom, report, mapper in [('Album.3F',{},'3F'),('Album.3e',{},'3E'),('Export.bin',dict(stella_type='3F'),'3F')]:
                args = playback_command('Stella',rom,report,folder)
                self.assertEqual(args[args.index('-type')+1],mapper)
                self.assertNotIn('-dev.thumb.cyclefactor',args)
