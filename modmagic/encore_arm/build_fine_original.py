"""Rebuild the checked-in graphics routine used by the original Harmony encoder."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from .build import FIRMWARE, find_zig

def main(meters=False):
    cc=find_zig(None)
    with TemporaryDirectory() as directory:
        scratch=Path(directory)
        script=scratch/'raster.ld'
        script.write_text('SECTIONS { . = 0xf00; .text : { *(.entry) *(.text*) *(.rodata*) } '
                          '/DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment*) } }')
        obj=scratch/'raster.o'
        subprocess.run([cc,'cc','-target','thumb-freestanding-eabi','-mcpu=arm7tdmi','-mthumb','-Oz',
                        '-ffreestanding','-fno-builtin','-ffunction-sections','-fdata-sections','-c',
                        FIRMWARE/('meter_original.c' if meters else 'fine_original.c'),'-o',obj],check=True)
        output=scratch/'raster.bin'
        subprocess.run([cc,'ld.lld','--gc-sections','-e','fine_original','-T',script,'--oformat=binary',
                        obj,'-o',output],check=True)
        data=output.read_bytes()
        if len(data)>0x8f4:raise ValueError('Original raster exceeds its flash reservation.')
        (FIRMWARE/('meter-original.bin' if meters else 'fine-original.bin')).write_bytes(data)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meters',action='store_true')
    main(parser.parse_args().meters)
