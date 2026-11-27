"""Regenerate the song-independent original Harmony runtime with Zig 0.14.1."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from .build import FIRMWARE, find_zig
from .kernel import riot_kernel
from .pack import _write_scope_assets


def compile_runtime(work, output, playfield=False):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    _write_scope_assets(work, {})
    if playfield:
        from .classic import schedule,column_bit
        (work/'scope_assets.h').write_text('#define ENCORE_CLASSIC 1\nstatic const unsigned classic_bits[]={'+
            ','.join(str(column_bit(x)) for x in range(20))+'};\nstatic const unsigned char classic_slots[]={'+
            ','.join(map(str,schedule()))+'};\n',encoding='ascii')
    compiler = find_zig()
    flags = ['-target', 'thumb-freestanding-eabi', '-mcpu=arm7tdmi', '-mthumb', '-Os',
             '-ffreestanding', '-fno-builtin', '-fno-stack-protector', '-fno-unwind-tables',
             '-fno-asynchronous-unwind-tables', '-ffunction-sections', '-fdata-sections',
             '-DORIGINAL_HARMONY_FLASH', f'-DENCORE_SPRITE_SCOPE={int(not playfield)}', '-DENCORE_RATE=4',
             '-I', str(work), '-I', str(FIRMWARE)]
    if playfield:flags.append('-DORIGINAL_PLAYFIELD')
    objects = []
    for source in ('cart.c', 'switch.S', 'original32.S'):
        obj = Path(source).stem + '.o'
        subprocess.run([compiler,'cc',*flags,'-c',FIRMWARE/source,'-o',obj],cwd=work,check=True)
        objects.append(obj)
    padding = []
    from ..original_playfield import kernel
    image_kernel=kernel(padding) if playfield else riot_kernel(sprite_scope=True,free_padding=padding)
    kernel_end = (0xc00+len(image_kernel)+3)&~3
    kernel_padding = (0xc00+padding[0][0]+3)&~3
    assert 0xc00+padding[0][1] == 0xd00
    subprocess.run([compiler,'ld.lld','--gc-sections','-Map=cart.map',f'--defsym=__kernel_end={kernel_end}',
                    f'--defsym=__kernel_padding={kernel_padding}',
                    '-T',FIRMWARE/'original32.ld',*objects,'-o','cart.elf'],cwd=work,check=True)
    elf = (work/'cart.elf').read_bytes()
    entry, phoff = struct.unpack_from('<II', elf, 24)
    entsize, phnum = struct.unpack_from('<HH', elf, 42)
    assert entry == 0x1801
    image = bytearray()
    segments = []
    for i in range(phnum):
        kind, offset, address, _, size = struct.unpack_from('<5I',elf,phoff+i*entsize)
        if kind != 1 or not size or not address or address >= 0x40000000:
            continue
        assert (0x800 <= address < address+size <= 0xc00 or
                kernel_padding <= address < address+size <= 0xd00 or
                kernel_end <= address < address+size <= 0x17f4 or
                0x1800 <= address < address+size <= 0x1808)
        segments.append([address,size])
        image.extend(elf[offset:offset+size])
    symbol_names = ('original_open_pointer','original_block_pointer','original_slice_ticks','hsd_checkpoint','encore_colors','level_height',
                    'played','produced','underflows','ticks','line_no','active','scope_field','shown_scope','draw_stripes')
    if playfield:symbol_names=tuple(symbol_names[:4])+('played','produced','underflows','ticks','line_no','active','pf_span','pf_palette','pf_controls')
    matcher=re.compile(r'^\s*([0-9a-fA-F]+)\s+\w+\s+\w+\s+\d+\s+(\w+)$',re.M)
    symbols={name:int(address,16) for address,name in matcher.findall((work/'cart.map').read_text())
             if name in symbol_names}
    assert set(symbols)==set(symbol_names),set(symbol_names)-set(symbols)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    stem='original32-playfield' if playfield else 'original32-runtime'
    (output/(stem+'.bin')).write_bytes(image)
    info = dict(sha256=hashlib.sha256(image).hexdigest(),segments=segments,symbols=symbols)
    (output/(stem+'.json')).write_text(json.dumps(info,indent=2)+'\n',encoding='ascii')
    return info


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir',type=Path)
    parser.add_argument('--playfield',action='store_true')
    parser.add_argument('--output',type=Path,default=FIRMWARE)
    args=parser.parse_args()
    if args.work_dir:
        compile_runtime(args.work_dir,args.output,args.playfield)
    else:
        with tempfile.TemporaryDirectory() as scratch:
            compile_runtime(scratch,args.output,args.playfield)
