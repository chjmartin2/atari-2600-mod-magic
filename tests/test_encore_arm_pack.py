import hashlib
import json
import re
import struct
import unittest
import zlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from modmagic.encore_arm import RATES
from modmagic.encore_arm.export import _prepare_master, stage_player
from modmagic.encore_arm.pack import _pack_score, _write_scope_assets, pack_tracker
from modmagic.encore_arm.raster import header
from modmagic.mixer_fast import wide_title_bitmap
from modmagic.themes import palette


DEMO = Path(__file__).resolve().parents[1] / 'examples' / 'Mod-Magic-Demo.mod'


class EncoreArmPackTest(unittest.TestCase):
    def test_sequential_score_roundtrips_common_and_literal_notes(self):
        from modmagic.encore_arm.pack import score_payload
        events = [(i, {i % 4: (i % 31 + 1, i % 65, i % 2, 0xf0000000+i, i << 16)})
                  for i in range(300)]
        events.append((600, events[0][1]))
        notes, stream, width = score_payload(events, 601, sequential='inline')
        self.assertEqual((len(notes), width), (255, 1))
        pos = frame = 0
        decoded = []
        while stream[pos]:
            duration, mask = stream[pos:pos+2]
            pos += 2
            changes = {}
            for channel in range(4):
                if mask & (1 << channel):
                    token = stream[pos]
                    pos += 1
                    if token == 255:
                        step, offset, flags, gain = struct.unpack_from('<IHBB', stream, pos)
                        pos += 8
                        sid, trigger = flags & 31, flags >> 7
                    else:
                        step, offset, sid, gain, trigger = notes[token]
                    changes[channel] = (sid, gain, trigger, step, offset << 16)
            if changes:
                decoded.append((frame, changes))
            frame += duration
        self.assertEqual(decoded, events)
        self.assertEqual((pos, frame), (len(stream)-1, 601))

    def test_fragment_addresses_survive_with_and_without_normalization(self):
        master = _prepare_master(DEMO, None, None, None, None)
        gain = dict(multiplier=3, bias=-4, shift=1)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for normalization in (gain, None):
                with self.subTest(normalization=normalization):
                    tracker = replace(master, report=dict(master.report, normalization=normalization))
                    info = pack_tracker(tracker, directory, hot_bytes=0, tile_order=[])
                    song = (directory / 'song.h').read_text()
                    self.assertRegex(song, r'song_tiles\[\] = \{\s*\d+')
                    self.assertEqual('#define NORMALIZE_GAIN 3' in song, bool(normalization))
                    self.assertEqual(info['normalization'], normalization)

    def test_save_as_keeps_encore_bank_name_and_rewrites_preview_reference(self):
        from modmagic.export_files import StagedExport

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            staged = StagedExport(folder/'PLAYER.CU', sidecars=['PLAYER.json','PLAYER.cu.wav','BANK.BIN'])
            try:
                staged.staged.write_bytes(b'player')
                staged.staged.with_name('PLAYER.cu.wav').write_bytes(b'audio')
                staged.staged.with_name('BANK.BIN').write_bytes(b'expected bank')
                staged.staged.with_name('PLAYER.json').write_text(json.dumps(
                    dict(player='PLAYER.CU', preview_audio='PLAYER.cu.wav', bank='BANK.BIN')))
                target = folder/'saved'/'New Player.CU'
                target.parent.mkdir()
                bank = target.with_name('BANK.BIN')
                bank.write_bytes(b'another bank')
                with self.assertRaisesRegex(FileExistsError,'different sample bank'):
                    staged.publish(target)
                self.assertFalse(target.exists())
                self.assertTrue(staged.staged.is_file())
                bank.unlink()
                self.assertEqual(staged.publish(target),target)
                info = json.loads(target.with_name('New Player.cu.json').read_text())
                self.assertEqual(info,dict(player='New Player.CU', preview_audio='New Player.cu.wav', bank='BANK.BIN'))
                self.assertEqual(bank.read_bytes(),b'expected bank')
                self.assertEqual(target.with_name(info['preview_audio']).read_bytes(),b'audio')
            finally:
                staged.close()

    def test_external_price_matches_aligned_expanded_packets_and_embedded_score_limit(self):
        from modmagic.convert import Prepared
        from modmagic.encore_arm.fit import PhysicalFit
        from modmagic.encore_arm.pack import BANK_HEADER_BYTES, _sample_bank, external_packet_bytes
        blank=Prepared(np.zeros(1,np.int16),b'\x88',1,4,1)
        n=518
        packets=[blank,Prepared(np.ones(n,np.int16),bytes(n),n,8,1),
                 Prepared(np.ones(n,np.int16),bytes(n//2),n,4,1),
                 Prepared(np.ones(n,np.int16),bytes(256+(n+15)//16),n,16,1),
                 Prepared(np.ones(n,np.int16),bytes(36),n,257,1)]
        self.assertEqual([external_packet_bytes(p) for p in packets],[0,1024,512,512,1024])
        self.assertEqual(_sample_bank(packets)[1],BANK_HEADER_BYTES+3072)
        fit=PhysicalFit(Path('.'),'1x',262,None,0,None)
        big=Prepared(np.ones(65535,np.int16),bytes(68),65535,257,1)
        oversized=SimpleNamespace(prepared=[big]*8,report={'rom_sha256':'outer'})
        self.assertFalse(fit.accepts(oversized,None))
        self.assertIn('Sector-aligned',fit.rejections['outer'])
        many=SimpleNamespace(prepared=[blank],report={'rom_sha256':'inner'},frames=14000,
                             events=[(frame,{}) for frame in range(14000)])
        self.assertTrue(fit.accepts(many,None))

    def test_event_stream_placement_and_embedded_fallback(self):
        from modmagic.encore_arm.pack import event_layout, BANK_SIZE
        small = bytes(range(64))
        self.assertEqual(event_layout(small, 1, BANK_SIZE), (0x500, small, b'', [], BANK_SIZE))
        large = small * 64
        self.assertEqual(event_layout(large, 1, 4096), (4096, large, b'', [], 8192))
        self.assertEqual(event_layout(large, 1, BANK_SIZE), (None, b'', large, [], BANK_SIZE))

    def test_physical_title_and_theme_match_the_tracker_master(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for cycle in (False, True):
                _write_scope_assets(path, dict(theme='City Skyline', brightness=-1, cycle=cycle, scope_gain=2))
                text = (path / 'scope_assets.h').read_text()
                self.assertIn('#define ENCORE_SCOPE_GAIN 2', text)
                blocks = re.findall(r'= \{(.*?)\};', text, flags=re.S)
                title, colors = [bytes(map(int, re.findall(r'\d+', block))) for block in blocks]
                self.assertEqual(title, wide_title_bitmap())
                master = palette('City Skyline', cycle, -1)
                self.assertEqual(colors, bytes(master[phase * 256 + 192 - row]
                                              for phase in range(4) for row in range(17)))

    def test_2x_zone_assets_keep_disabled_and_waveform_regions_clear(self):
        from modmagic.visual_assets import zone_stamp_pixels
        from modmagic.visual_recipe import Recipe, ZoneEffect, output_issue

        recipe = Recipe(mode='zones', zone_layout='feature', zones=(
            ZoneEffect('scope'), ZoneEffect('circle', enabled=False), ZoneEffect('vu')))
        self.assertEqual(Recipe.read(recipe.data()), recipe)
        self.assertIsNotNone(output_issue(recipe, 'encore-arm', '2x'))
        self.assertIsNotNone(output_issue(recipe, 'encore-arm', '1x'))
        pixels = zone_stamp_pixels(recipe, 1)
        self.assertFalse(pixels[:12].any())
        self.assertFalse(pixels[12:, :48].any())
        self.assertTrue(pixels[12:, 48:].any())
        split = Recipe(mode='zones', zone_layout='split',
                       zones=(ZoneEffect('circle'), ZoneEffect('scope', filled=True)))
        with TemporaryDirectory() as tmp:
            _write_scope_assets(Path(tmp), {'visualization': split.data()})
            header = (Path(tmp) / 'scope_assets.h').read_text()
        self.assertIn('#define STUDIO_SCOPE_X 48', header)
        self.assertIn('#define STUDIO_SCOPE_COLUMNS 48', header)

    def test_2x_playfield_uses_twenty_columns_and_stacked_zones(self):
        from modmagic.visual_assets import zone_sprite_frames, zone_stamp_pixels
        from modmagic.visual_recipe import Recipe, ZoneEffect, output_issue

        recipe = Recipe(mode='zones', zone_renderer='playfield', zone_layout='triple', zones=(
            ZoneEffect('scope'), ZoneEffect('circle', enabled=False), ZoneEffect('vu')))
        self.assertIsNotNone(output_issue(recipe,'encore-arm','2x'))
        pixels = zone_stamp_pixels(recipe, 1)
        self.assertEqual(pixels.shape,(24,20))
        self.assertFalse(pixels[:16].any())
        self.assertTrue(pixels[16:].any())
        self.assertEqual(len(zone_sprite_frames(recipe)),8*25*3*2)
        split = replace(recipe,zone_layout='split',zones=recipe.zones[:2])
        self.assertIsNotNone(output_issue(split,'encore-arm','2x'))

    def test_classic_scope_migrates_old_layouts_and_uses_the_exported_palette(self):
        from modmagic.encore_arm import classic
        from modmagic.encore_arm.pack import _write_classic_assets
        from modmagic.visual_raster import cartridge_picture
        from modmagic.visual_recipe import Layer, Recipe, ZoneEffect, available_modes, classic_recipe, output_issue
        from modmagic.visual_render import Analysis, RGB

        old = Recipe(mode='zones', zone_layout='full', zones=(ZoneEffect('circle'),),
                     layers=(Layer(theme='Fire'),))
        recipe = classic_recipe(old)
        self.assertEqual(recipe.classic_palette, 'Fire')
        self.assertEqual(Recipe.read(recipe.data()), recipe)
        self.assertEqual(classic.colors(classic_recipe().classic_palette), (0xc6, 0x0a))
        signal = np.tile(np.sin(np.arange(1024)*np.pi/64), (4, 1))
        for rate in RATES:
            from modmagic.low_scenes import GROUPS
            self.assertEqual(available_modes('encore-arm', rate), ('classic',*(n for n in GROUPS.get(('encore-arm',rate),()) if n!='Quartz Cathedral')))
            self.assertIsNone(output_issue(recipe, 'encore-arm', rate))
            image, _ = cartridge_picture(old, old.mode, 'encore-arm', rate, Analysis(signal, .04), 0)
            np.testing.assert_array_equal(image[:, :80], image[:, 80:])
            actual_colors = set(map(tuple, np.unique(image.reshape(-1, 3), axis=0)))
            self.assertEqual(actual_colors, {tuple(RGB[c >> 1]) for c in classic.colors('Fire')})
        with TemporaryDirectory() as tmp:
            _write_classic_assets(Path(tmp), {'visualization': old.data()})
            header = (Path(tmp) / 'scope_assets.h').read_text()
            self.assertIn('#define ENCORE_CLASSIC 1', header)
            self.assertNotIn('encore_title', header)
            bg, trace = classic.colors('Fire')
            self.assertIn(f'#define CLASSIC_BACKGROUND {bg}', header)
            self.assertIn(f'#define CLASSIC_TRACE {trace}', header)

    def test_arm_and_6507_agree_on_the_raster_schedule(self):
        firmware = DEMO.parents[1] / 'modmagic' / 'encore_arm' / 'firmware'
        self.assertEqual((firmware / 'raster.h').read_text(), header())

    def test_filled_scope_changes_every_column_on_the_same_scanline(self):
        import ctypes as ct
        import sys
        from modmagic.encore_arm.build import build_player, find_zig
        from modmagic.encore_arm.classic import Design
        from modmagic.stella_original import LIBRARY, _console
        from modmagic.visual_recipe import classic_recipe

        if sys.platform != 'win32' or ct.sizeof(ct.c_void_p) != 8 or not LIBRARY.is_file():
            self.skipTest('Requires the bundled Windows Stella core.')
        try:
            zig = find_zig(None)
        except FileNotFoundError as exc:
            self.skipTest(str(exc))

        active_fields = 0
        previous_picture = None
        changes = []
        def video(ptr, width, height, pitch):
            nonlocal active_fields, previous_picture
            if not ptr or width != 160 or field < 6:
                return
            words = (ct.c_uint32 * (height * pitch // 4)).from_address(ptr)
            frame = np.ctypeslib.as_array(words).reshape(height, -1)
            # The core returns 14 overscan lines above the 192-line picture.
            blocks = (frame[14:206, :width] & 0xffffff).reshape(16, 12, width)
            if np.any(blocks[7, 6] != blocks[8, 6]):
                active_fields += 1
            self.assertFalse(np.any(blocks != blocks[:, 6:7]), f'Stepped edge in field {field}')
            picture = blocks[:, 6].tobytes()
            if previous_picture is not None and previous_picture != picture:
                changes.append(field)
            previous_picture = picture

        recipe = replace(classic_recipe(), design=Design('Filled scope', background='Black', rotate=True))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            master = _prepare_master(DEMO, None, None, None, None)
            info = pack_tracker(master, directory, appearance={'visualization': recipe.data()})
            cart = build_player(directory, directory/'SCOPE.CU', 524, zig=zig)
            with _console(cart, video, bank=directory/info['bank']) as (api, errors):
                run = api('retro_run', None)
                for field in range(120):
                    run()
                    if errors:
                        raise errors[0]
            self.assertGreater(active_fields, 0)
            self.assertGreater(len(changes), 2)
            self.assertEqual(min(np.diff(changes)), 4)

    def test_large_video_kernel_can_reclaim_a_cache_page(self):
        calls = []
        def link(pack, target, spf, *, zig=None, metrics=None):
            calls.append((pack / 'hot.h').stat().st_size)
            if len(calls) == 1:
                raise RuntimeError("ld.lld: error: section '.text' will not fit in region 'PROGRAM': overflowed by 23 bytes")
            target.write_bytes(b'player')

        with TemporaryDirectory() as tmp, patch('modmagic.encore_arm.build.build_player', side_effect=link):
            stage, info = stage_player(DEMO, Path(tmp) / 'TEST.CU', '2x')
            try:
                self.assertLess(calls[1], calls[0])
                self.assertEqual(info['player_bytes'], 6)
            finally:
                stage.close()

    def test_note_dictionary_crosses_byte_boundary_and_splits_long_silence(self):
        voices = [(600+i, {3:(2, 64, 1, i, 0)}) for i in range(258)]
        notes, stream, width = _pack_score(voices, 858)
        self.assertEqual(width, 2)
        self.assertEqual(stream[:6], bytes((255, 0, 255, 0, 90, 0)))
        self.assertEqual(stream[-9:], bytes((1, 8, 0, 1, 1, 8, 1, 1, 0)))
        self.assertEqual(notes[-1], (257, 0, 2, 64, 1))

    def test_large_score_retains_events_and_rounding_with_harmony_codec(self):
        from modmagic.encore_arm.pack import score_payload
        from modmagic.event_codec import decode, information

        numerator, denominator, units = 786713, 655000, 7000
        def frame(tick):
            return (tick*numerator + denominator//2)//denominator
        events = [(frame(tick), {c: (c+1, (tick+c)%8, int(tick%3 == 0), 16400+c, 0)
                                  for c in range(4)}) for tick in range(units)]
        notes, packed, width = score_payload(events, frame(units),
                                            dict(numerator=numerator, denominator=denominator, units=units))
        self.assertEqual((notes, width), ([], 0))
        self.assertLess(len(packed), 26624)
        self.assertEqual(information(packed, 0)['numerator'], numerator)
        self.assertEqual(decode(packed, 0), (events, {0: False}, frame(units)))
        from modmagic.encore_arm.pack import event_layout
        _, stream, tables, tracks, _ = event_layout(packed, width, 4096)
        meta = information(packed, 0)
        for (start, size, records, count, waits, nwait), (s, r, w) in zip(meta['descriptors'], tracks):
            self.assertEqual(stream[s:s+size], packed[start:start+size])
            self.assertEqual(tables[r:r+start-records], packed[records:start])
            self.assertEqual(tables[w:w+2*nwait], packed[waits:waits+2*nwait])

    def test_different_rates_reuse_exact_sample_bank_and_expose_rate(self):
        master = _prepare_master(DEMO, None, None, None, None)
        def compiler_fixture(pack, target, spf, *, zig=None, metrics=None):
            target.write_bytes(struct.pack('<I', spf))
        with TemporaryDirectory() as tmp, patch('modmagic.encore_arm.export._prepare_master', return_value=master), \
                patch('modmagic.encore_arm.build.build_player', side_effect=compiler_fixture):
            directory = Path(tmp)
            names = set()
            for rate, spf in RATES.items():
                target = directory / (str(spf) + '.CU')
                stage, info = stage_player(DEMO, target, rate)
                with self.subTest(rate=rate):
                    self.assertFalse(target.exists())
                    stage.publish()
                    self.assertEqual(struct.unpack('<I', target.read_bytes()), (spf,))
                    self.assertEqual(info['samples_per_frame'], spf)
                    bank = (directory / info['bank']).read_bytes()
                    names.add(info['bank'])
                    magic, size, crc, prefix = struct.unpack_from('<8sII16s', bank)
                    data = bank[512:info['bank_used_bytes']]
                    self.assertEqual((magic, size, len(bank)), (b'NESBANK1', 524288, 524288))
                    self.assertEqual(crc, zlib.crc32(data))
                    self.assertEqual(prefix, hashlib.sha256(data).digest()[:16])
            self.assertEqual(len(names), 1)
            # A physical export beside an existing software tracker cartridge
            # must leave the original cartridge's reopen metadata intact.
            old_report = directory / 'same.json'
            old_report.write_text('{"rom_sha256":"retained"}')
            stage, _ = stage_player(DEMO, directory / 'same.CU', '1x', master=directory / 'same.cdf')
            stage.publish()
            self.assertTrue((directory / 'same.cu.json').is_file())
            self.assertEqual(old_report.read_text(), '{"rom_sha256":"retained"}')
            with self.assertRaisesRegex(ValueError, 'dual TIA'):
                pack_tracker(replace(master, report=dict(master.report, led_filter=True)), directory)
