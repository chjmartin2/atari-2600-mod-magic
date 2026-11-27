"""Run the original Harmony menu's 32 KiB BIN load and embedded ARM entry in HBIOS 1.06.

Usage: python -m validation.harmony_bin_boot path/to/hbios_ntsc.bin song.bin [song2.bin]
Requires the optional Unicorn Python package. Obtain the NTSC BIOS from HarmonyCart 2.0
(https://github.com/sa666666/harmonycart/releases/tag/release-2.0).
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


BIOS_SHA256 = '0fd798a10dd7f54c7509a7a260ce1f305d9d582e7b263dabe9f50e6b6a810aa9'
RAM = 0x40000000
CUSTOM_STUB = 0x18400
DETECTOR = 0x2400


def _boot(bios, image, extension):
    from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_HOOK_CODE
    from unicorn.arm_const import (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
                                   UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7, UC_ARM_REG_SP,
                                   UC_ARM_REG_LR, UC_ARM_REG_PC)
    cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
    cpu.mem_map(0, 32768)
    cpu.mem_map(RAM, 8192)
    # Mock file/FAT/device handles stay outside target memory. The HBIOS
    # program, game, stack and EEPROM bootstrap use the real device addresses.
    handles = 0x20000000
    cpu.mem_map(handles, 0x1000)
    file, fat, device = handles, handles+0x100, handles+0x200
    def word(address):
        return int.from_bytes(cpu.mem_read(address, 4),'little')
    def set_word(address, value):
        cpu.mem_write(address, struct.pack('<I',value))
    cpu.mem_write(0,bios[:1024])
    cpu.mem_write(RAM,bios[0x400:0x2400])
    cpu.mem_write(file+4,extension.encode('ascii')+b'\0')
    set_word(file+0x14,len(image))
    set_word(fat+0x20,RAM+512)
    stack = RAM+0x1fc0
    cpu.mem_write(stack,struct.pack('<5I',*([device]*5)))
    regs = (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3)
    for reg, value in zip(regs,(device,fat,0,file)):
        cpu.reg_write(reg,value)
    cpu.reg_write(UC_ARM_REG_SP,stack)
    serial_commands, file_reads = [], []

    def services(uc, address, size, user):
        # Only leaf services are modeled: FAT reads, flash/EEPROM I/O and
        # division. Selection, offsets, memory placement and branches execute
        # as the original BIOS Thumb instructions from the pinned image.
        offset = address-RAM+0x400
        r0,r1,r2,r3 = (uc.reg_read(reg) for reg in regs)
        if offset == 0xfa0:
            sp = uc.reg_read(UC_ARM_REG_SP)
            dst, count, pos = word(sp), word(sp+4), word(r2+0x1c)
            if pos+count > len(image):
                raise ValueError('HBIOS read beyond the game file.')
            uc.mem_write(dst,image[pos:pos+count])
            set_word(r2+0x1c,pos+count)
            file_reads.append(dict(file_offset=pos, byte_count=count, destination=dst))
        elif offset == 0x1d68:
            uc.mem_write(r2,bios[r1:r1+r3])
        elif offset == 0x1f0c:
            uc.mem_write(r1,bytes(uc.mem_read(r2,r3)))
        elif offset == 0x20dc:
            uc.reg_write(UC_ARM_REG_R1,r0%r1)
            uc.reg_write(UC_ARM_REG_R0,r0//r1)
            uc.reg_write(UC_ARM_REG_PC,uc.reg_read(UC_ARM_REG_LR))
            return
        elif offset in (0x1d84,0x1dfc):
            serial_commands.append(offset)
        elif offset not in (0x130c,0x1ea0):
            return
        uc.reg_write(UC_ARM_REG_R0,0)
        uc.reg_write(UC_ARM_REG_PC,uc.reg_read(UC_ARM_REG_LR))

    hook = cpu.hook_add(UC_HOOK_CODE,services)
    cpu.emu_start(RAM+0x1129,RAM+0x1418,count=900000)
    if cpu.reg_read(UC_ARM_REG_PC) != RAM+0x1418:
        raise ValueError('HBIOS did not reach its EEPROM handoff.')
    cpu.hook_del(hook)
    source, count, target = (cpu.reg_read(reg) for reg in (UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7))
    observed = dict(eeprom_offset=source, eeprom_bytes=count, handoff_address=target,
                    external_bank_commands=len(serial_commands), file_reads=file_reads)
    if source == CUSTOM_STUB:
        if (count,target) != (4096,RAM+1024):
            raise ValueError('Unexpected custom bootstrap geometry.')
        staged = bytes(cpu.mem_read(RAM,1024)) + bytes(cpu.mem_read(1024,32768-1024))
        if staged != image:
            raise ValueError('HBIOS staged different song data.')
        # The real flash-resident EEPROM transfer routine bit-bangs the device.
        # Model just that transfer, then execute the original custom stub through
        # its CRC checks, dispatch setup and branch into the cartridge.
        cpu.mem_write(target,bios[source:source+count])
        entry = word(RAM+0x28)
        if not RAM <= entry < RAM+1024 or entry%4:
            raise ValueError('Unexpected ARM entry in the original Harmony player.')
        cpu.emu_start(target,entry,count=500000)
        if cpu.reg_read(UC_ARM_REG_PC) != entry:
            raise ValueError('The HBIOS custom stub failed to enter the cartridge driver.')
        # The 32 KiB CDFJ+ SD entry preserves the first 1 KiB in SRAM
        # and relocates the upper 1 KiB of its dispatcher from internal flash.
        # The HBIOS bootstrap writes its own 64-byte routine at $2C..$6B.
        after_copy = RAM+0x16c
        if entry != RAM+0x13c:
            raise ValueError('The double-rate CDFJ+ driver has an unexpected SD entry.')
        cpu.emu_start(entry,after_copy,count=2000)
        resident = bytes(cpu.mem_read(RAM,2048))
        if (cpu.reg_read(UC_ARM_REG_PC) != after_copy or resident[:0x2c] != image[:0x2c]
                or resident[0x6c:] != image[0x6c:2048]):
            raise ValueError('The original Harmony did not install the embedded CDFJ+ driver in SRAM.')
        observed.update(staged_image_sha256=hashlib.sha256(staged).hexdigest(),arm_entry=entry,
                        after_driver_copy=after_copy, dispatcher_bytes_checked=2048-64,
                        sram_prefix_bytes=1024, internal_flash_suffix_bytes=32768-1024)
    return observed


def audit_bin(bios, image):
    if hashlib.sha256(bios).hexdigest() != BIOS_SHA256:
        raise ValueError('This audit requires the official HBIOS 1.06 NTSC binary.')
    if len(image) != 32768:
        raise ValueError('The original Harmony double-rate image must be 32 KiB.')
    normal = _boot(bios,image,'BIN')
    forced = _boot(bios,image,'CU')
    changed = bytearray(image)
    changed[0x20] ^= 1
    negative = _boot(bios,bytes(changed),'BIN')
    if (normal != forced or normal['eeprom_offset'] != CUSTOM_STUB or normal['external_bank_commands']
            or negative['eeprom_offset'] != DETECTOR):
        raise ValueError('The original Harmony BIN did not pass custom-driver detection and controls.')
    return dict(hbios_ntsc_sha256=BIOS_SHA256, binary=normal, forced_extension=forced,
                damaged_signature_detector=negative['eeprom_offset'], passed=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bios',type=Path)
    parser.add_argument('rom',nargs='+',type=Path)
    args = parser.parse_args()
    bios = args.bios.read_bytes()
    print(json.dumps({rom.name:audit_bin(bios,rom.read_bytes()) for rom in args.rom},indent=2))
