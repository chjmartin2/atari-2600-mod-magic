"""Link a trained whole-mix VQ stream to the 31.4 kHz Encore Vector Highway player."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct

from .build import FIRMWARE, build_player
from .classic import Design
from .gallery import description
from .pack import BANK_HEADER_BYTES, BANK_SIZE, _write_classic_assets, bank_filename
from .stage_screen import make_stage_page
from ..audio import FPS
from ..visual_recipe import classic_recipe


def _validate(book, stream, codec):
    points, codes, width, count = (codec[k] for k in ('points', 'codewords', 'id_bits', 'output_samples'))
    if not (1 <= points <= 1024 and 1 <= width <= 16 and 1 <= codes < (1 << width)):
        raise ValueError('Invalid vector dimensions or dictionary size.')
    if not 0 < count < 2**32 or count != codec['frames'] * 524:
        raise ValueError('The sample count must match the NTSC field count at 2x.')
    if len(book) != (points * codes * 5 + 7) // 8:
        raise ValueError('The dictionary length disagrees with its dimensions.')
    padded_book = book + b'\0'
    for pos in range(0, points * codes * 5, 5):
        byte = pos // 8
        level = (padded_book[byte] | padded_book[byte+1] << 8) >> (pos % 8) & 31
        if level > 30:
            raise ValueError('Dictionary contains an invalid dual-TIA level.')

    pos = 0
    def read(n):
        nonlocal pos
        start = pos // 8
        value = int.from_bytes(stream[start:(pos+n+7)//8], 'little') >> (pos % 8)
        pos += n
        if pos > len(stream) * 8:
            raise ValueError('Truncated VQ stream.')
        return value & ((1 << n) - 1)

    literals = 0
    for _ in range((count + points - 1) // points):
        code = read(width)
        if code == (1 << width) - 1:
            literals += 1
            for _ in range(points):
                if read(5) > 30:
                    raise ValueError('Literal contains an invalid dual-TIA level.')
        elif code >= codes:
            raise ValueError('Codeword index is outside the dictionary.')
    if len(stream)*8-pos >= 8 or read(len(stream)*8-pos):
        raise ValueError('Unexpected trailing data in VQ stream.')
    return literals


def _array(name, data):
    return 'static const uint8_t ' + name + '[] = {\n' + ',\n'.join(
        ','.join(str(v) for v in data[i:i+32]) for i in range(0, len(data), 32)) + '\n};\n'


def build(codec_dir, stream_file, player, build_dir, *, slice_ticks=None):
    codec = json.loads((codec_dir/'codec.json').read_text())
    book = (codec_dir/'book.bin').read_bytes()
    stream = stream_file.read_bytes()
    literal_vectors = _validate(book, stream, codec)
    used = BANK_HEADER_BYTES + len(stream)
    if used > BANK_SIZE:
        raise ValueError('VQ stream and Encore READY staging screen exceed 512 KiB.')
    bank_name = bank_filename(player.with_suffix('.BIN').name)
    signature = hashlib.sha256(book + stream + struct.pack('<4I', *(codec[k] for k in
        ('points','codewords','id_bits','output_samples')))).digest()
    bank = bytearray(BANK_SIZE)
    bank[:BANK_HEADER_BYTES] = make_stage_page()
    bank[:32] = b'MMVQENC1' + signature[:24]
    if bank[:BANK_HEADER_BYTES].count(b'\x85\x3f') >= 2:
        raise ValueError('Bank header collides with the Encore BIOS mapper signature.')
    bank[BANK_HEADER_BYTES:used] = stream
    build_dir.mkdir(parents=True, exist_ok=True)
    recipe = replace(classic_recipe(), classic_palette='Desert Sunset',
                     design=Design(scene='Vector Highway', background='Black', rotate=True))
    _write_classic_assets(build_dir, {'visualization':recipe.data()})
    specs = {'POINTS':codec['points'], 'CODES':codec['codewords'], 'ID_BITS':codec['id_bits'],
             'SAMPLES':codec['output_samples'], 'STREAM_OFFSET':BANK_HEADER_BYTES, 'STREAM_END':used}
    header = ''.join(f'#define WAVE_{k} {v}u\n' for k,v in specs.items())
    header += f'#define WAVE_FAT_NAME "{bank_name[:-4]:<8}BIN"\n'
    header += _array('wave_header', bank[:32]) + _array('wave_book', book + b'\0')
    (build_dir/'waveform_song.h').write_text(header, encoding='ascii')
    metrics = {}
    build_player(build_dir, player, 524, build_dir=build_dir/'link', metrics=metrics,
                 slice_ticks=slice_ticks, source_overrides={'mix.c':FIRMWARE/'waveform_vq.c'})
    (player.parent/bank_name).write_bytes(bank)
    info = dict(player=player.name, bank=bank_name, player_sha256=hashlib.sha256(player.read_bytes()).hexdigest(),
                bank_sha256=hashlib.sha256(bank).hexdigest(), bank_bytes=BANK_SIZE, bank_used_bytes=used,
                staging_page_bytes=BANK_HEADER_BYTES, stream_bytes=len(stream), book_bytes=len(book),
                codec='Whole-mix waveform VQ', codewords=codec['codewords'], points=codec['points'],
                id_bits=codec['id_bits'], literal_vectors=literal_vectors, song_samples=codec['output_samples'],
                frames=codec['frames'], samples_per_frame=524, output_rate_hz=FPS*524,
                visualization=description(recipe), custom_playfield=True, **metrics)
    player.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('codec_dir', 'stream', 'player', 'build_dir'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--slice-ticks', type=int)
    args = parser.parse_args()
    report = build(args.codec_dir, args.stream, args.player, args.build_dir, slice_ticks=args.slice_ticks)
    print(json.dumps({k:report[k] for k in ('program_free_bytes','bank_used_bytes','timing_symbols')}))
